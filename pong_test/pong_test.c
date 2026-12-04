/**
 * PONG TEST
 *
 * One big boid bouncing around a 640x480 VGA screen. A paddle on the left
 * side is moved up and down with a slide pot on GPIO 28 (ADC, same setup
 * as Lab 1): max voltage = paddle at the top, 0 V = paddle at the bottom. The ball bounces off the top, right and
 * bottom walls and off the paddle. Every bounce speeds the ball up a bit.
 * Each paddle hit is a point; if the ball gets past the paddle the score
 * resets to 0 and the ball respawns in the center with a random velocity.
 *
 * Structure follows uart_collision_left: 16-bit fixed point boid,
 * protothreads, animation thread waits on draw_start_signal() each frame,
 * a slow stats thread does the sprintf so the animation thread doesn't.
 *
 * HARDWARE CONNECTIONS
 *  - GPIO 2  ---> Push Button ---> GND (resets score)
 *  - GPIO 28 ---> Slide pot wiper (ADC channel 2), pot ends to 3.3V and GND
 *  - GPIO 16 ---> VGA Hsync
 *  - GPIO 17 ---> VGA Vsync
 *  - GPIO 18 ---> VGA Green lo-bit --> 470 ohm resistor --> VGA_Green
 *  - GPIO 19 ---> VGA Green hi_bit --> 330 ohm resistor --> VGA_Green
 *  - GPIO 20 ---> 330 ohm resistor ---> VGA-Blue
 *  - GPIO 21 ---> 330 ohm resistor ---> VGA-Red
 *  - RP2350 GND ---> VGA-GND
 *
 * RESOURCES USED
 *  - PIO state machines 0, 1, and 2 on PIO instance 0 (VGA)
 *  - DMA channels (2, by claim mechanism) (VGA)
 *  - ADC channel 2 (slide pot)
 *  - GPIO IRQ for the button
 */

// Include the VGA graphics
#include "VGA/vga16_graphics_v3.h"

// Include standard libraries
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <stdint.h>

// Include Pico libraries
#include "pico/stdlib.h"
#include "pico/rand.h"

// Include hardware libraries
#include "hardware/clocks.h"
#include "hardware/gpio.h"
#include "hardware/adc.h"

// Include protothreads
#include "pt_cornell_rp2040_v1_4.h"

// === 16-bit fixed point (same as Lab 2) =============================
// fix11_5: position, 11 int bits,  5 frac bits  (range -1024..+1023.97, res 1/32 px)
// fix5_11: velocity,  5 int bits, 11 frac bits  (range -16..+15.9995 px/frame, res 1/2048)
typedef short fix11_5 ;
typedef short fix5_11 ;

#define POS_FRAC 5
#define VEL_FRAC 11

#define int_to_pos(x)   ((fix11_5)((long)(x) * (1 << POS_FRAC)))
#define int_to_vel(x)   ((fix5_11)((long)(x) * (1 << VEL_FRAC)))
#define pos_to_int(a)   ((int)((a) >> POS_FRAC))

// Velocity (Q5.11, px/frame) -> position step (Q11.5), rounded to nearest
#define vel_to_pos_step(v) \
  ((fix11_5)(((v) + (1 << (VEL_FRAC - POS_FRAC - 1))) >> (VEL_FRAC - POS_FRAC)))

// === screen ==========================================================
#define SCREEN_W 640
#define SCREEN_H 480

// === ball ============================================================
// Drawn as a BALL_SIZE x BALL_SIZE square, (x,y) is the top left corner
#define BALL_SIZE 12

// Walls get a 1 px white line (top, right, bottom), keep the ball inside it.
// No wall on the left -- that's where the paddle is.
#define Y_MIN int_to_pos(1)
#define Y_MAX int_to_pos(SCREEN_H - 1 - BALL_SIZE)
#define X_MAX int_to_pos(SCREEN_W - 1 - BALL_SIZE)

// Respawn point: ball centered on the screen
#define CENTER_X int_to_pos((SCREEN_W - BALL_SIZE) / 2)
#define CENTER_Y int_to_pos((SCREEN_H - BALL_SIZE) / 2)

// Respawn speed, raw fix5_11 (2048 = 1 px/frame)
// |vx| in 2..4 px/frame so it always actually heads somewhere sideways,
// vy in -3..+3 px/frame
#define MIN_VX 4096
#define MAX_VX 8192
#define MAX_VY 6144

// Every collision (wall or paddle) adds energy: velocity *= SPEEDUP_NUM/16
// 17/16 = +6.25% per bounce. Each component is capped at MAX_SPEED so the
// fix5_11 never overflows (limit is ~16 px/frame) and the ball stays drawable.
#define SPEEDUP_NUM 17
#define MAX_SPEED   24576               // 12 px/frame

// === paddle ==========================================================
#define PADDLE_H     (SCREEN_H / 6)     // 1/6 of the screen height = 80 px
#define PADDLE_W     6
#define PADDLE_X     10                 // left edge of the paddle
#define PADDLE_FACE  int_to_pos(PADDLE_X + PADDLE_W)   // the side the ball hits
#define PADDLE_Y_MIN 1
#define PADDLE_Y_MAX (SCREEN_H - 1 - PADDLE_H)

// === GPIO pins ====================================================
#define BUTTON_PIN 2
#define POT_PIN    28   // slide pot wiper
#define POT_MUX    2    // GPIO 28 = ADC channel 2
#define ADC_MAX    4095 // 12-bit ADC

// what is a Boid? this is a boid
typedef struct {
  fix11_5  x;
  fix11_5  y;
  fix5_11  vx;
  fix5_11  vy;
} Boid;

Boid ball ;

// paddle top y in pixels -- set from the slide pot every frame
int paddle_y = (SCREEN_H - PADDLE_H) / 2 ;

// paddle hits since the last miss (goes back to 0 when the ball gets past)
volatile int score = 0 ;

// set by the button IRQ, handled in the animation thread so the IRQ never
// touches the ball while it's being updated
volatile bool reset_request = false ;

// random raw fix5_11 in -max..+max
static fix5_11 randVel(int max)
{
  return (fix5_11)((int32_t)(get_rand_32() % (2 * max + 1)) - max) ;
}

// Put the ball in the center with a random velocity
void spawnBall(Boid* b)
{
  b->x = CENTER_X ;
  b->y = CENTER_Y ;

  b->vx = (fix5_11)(MIN_VX + (int32_t)(get_rand_32() % (MAX_VX - MIN_VX + 1))) ;
  if (get_rand_32() & 1) b->vx = -b->vx ;
  b->vy = randVel(MAX_VY) ;
}

// Scale one velocity component by SPEEDUP_NUM/16, clamped to +-MAX_SPEED.
// Done in 32 bits so the multiply can't overflow the short.
static fix5_11 boost(fix5_11 v)
{
  int32_t n = ((int32_t)v * SPEEDUP_NUM) / 16 ;
  if (n >  MAX_SPEED) n =  MAX_SPEED ;
  if (n < -MAX_SPEED) n = -MAX_SPEED ;
  return (fix5_11)n ;
}

// Add energy to the ball after a collision (keeps the direction)
static void speedUp(Boid* b)
{
  b->vx = boost(b->vx) ;
  b->vy = boost(b->vy) ;
}

// Move the ball one frame and handle walls + paddle.
// Only react if the ball is moving INTO a wall, so it's never handled twice.
void moveBall(Boid* b)
{
  fix11_5 old_x = b->x ;

  // Update position using velocity (vel is Q5.11, pos is Q11.5)
  b->x = b->x + vel_to_pos_step(b->vx) ;
  b->y = b->y + vel_to_pos_step(b->vy) ;

  // Top and bottom walls
  if (b->y < Y_MIN && b->vy < 0) {
    b->y  = Y_MIN ;
    b->vy = -b->vy ;
    speedUp(b) ;
  }
  else if (b->y > Y_MAX && b->vy > 0) {
    b->y  = Y_MAX ;
    b->vy = -b->vy ;
    speedUp(b) ;
  }

  // Right wall
  if (b->x > X_MAX && b->vx > 0) {
    b->x  = X_MAX ;
    b->vx = -b->vx ;
    speedUp(b) ;
  }

  // Paddle -- did the ball's left edge cross the paddle face this frame?
  if (b->vx < 0 && old_x >= PADDLE_FACE && b->x < PADDLE_FACE) {
    int ball_top = pos_to_int(b->y) ;
    int pad_top  = paddle_y ;
    // any vertical overlap between ball and paddle counts as a hit
    if (ball_top + BALL_SIZE > pad_top && ball_top < pad_top + PADDLE_H) {
      b->x  = PADDLE_FACE ;
      b->vx = -b->vx ;
      speedUp(b) ;
      score++ ;              // point for every paddle hit
    }
  }

  // Got all the way past the paddle (fully off the left side) -> death:
  // score back to zero, ball respawns at its starting speed
  if (b->x < int_to_pos(-BALL_SIZE)) {
    score = 0 ;
    spawnBall(b) ;
  }
}

// Read the slide pot and set the paddle position.
// ADC_MAX (max voltage) -> paddle at the top, 0 (0 V) -> paddle at the bottom.
// A little low-pass filter (1/4 new reading each frame) smooths ADC jitter.
void updatePaddle()
{
  static int pot_filt = ADC_MAX / 2 ;
  int raw = adc_read() ;
  pot_filt += (raw - pot_filt) >> 2 ;

  paddle_y = PADDLE_Y_MAX
           - (pot_filt * (PADDLE_Y_MAX - PADDLE_Y_MIN)) / ADC_MAX ;

  if (paddle_y < PADDLE_Y_MIN) paddle_y = PADDLE_Y_MIN ;
  if (paddle_y > PADDLE_Y_MAX) paddle_y = PADDLE_Y_MAX ;
}

// Draw the top, right and bottom walls
void drawWalls()
{
  drawHLine(0, 0,              SCREEN_W, WHITE) ;  // top
  drawHLine(0, SCREEN_H - 1,   SCREEN_W, WHITE) ;  // bottom
  drawVLine(SCREEN_W - 1, 0,   SCREEN_H, WHITE) ;  // right
}

static char char_buffer_score[24] ;

// Animation on core 0
static PT_THREAD (protothread_anim(struct pt *pt))
{
    // Mark beginning of thread
    PT_BEGIN(pt);
    while(1) {
      // Wait for the signal that the buffer's changed
      PT_YIELD_UNTIL(pt, draw_start_signal()) ;
      // Clear the buffer
      clearLowFrame(0, BLACK);

      if (reset_request) {
        reset_request = false ;
        score = 0 ;
        spawnBall(&ball) ;
      }

      updatePaddle() ;
      moveBall(&ball) ;

      // ball (x may be just off the left edge while it's leaving, so clip it)
      int bx = pos_to_int(ball.x) ;
      int by = pos_to_int(ball.y) ;
      if (bx >= 0) {
        fillRect(bx, by, BALL_SIZE, BALL_SIZE, WHITE) ;
      } else if (bx + BALL_SIZE > 0) {
        fillRect(0, by, bx + BALL_SIZE, BALL_SIZE, WHITE) ;
      }

      // paddle
      fillRect(PADDLE_X, paddle_y, PADDLE_W, PADDLE_H, GREEN) ;

      drawWalls() ;

      drawTextAscii(SCREEN_W / 2 - 30, 10, char_buffer_score, WHITE, BLACK) ;

      // NEVER exit while
    } // END WHILE(1)
  PT_END(pt);
} // animation thread

// Update the score text every 100 ms (like Lab 2's stupid thread, so the
// animation thread isn't doing sprintf every frame)
static PT_THREAD (protothread_stats(struct pt *pt))
{
    static int last_score = -1 ;

    PT_BEGIN(pt);
    while(1) {
      sprintf(char_buffer_score, "SCORE: %d", score) ;

      if (score != last_score) {
        printf("score %d\n", score) ;
        last_score = score ;
      }

      PT_YIELD_usec(100000) ;
    }
  PT_END(pt);
} // stats thread

// Button IRQ: just flag a reset, the animation thread handles it
static void button_irq(unsigned int gpio, long unsigned int events)
{
  if (gpio == BUTTON_PIN) {
    reset_request = true ;
  }
}

// ========================================
// === main
// ========================================
int main(){

  // The VGA PIO divisors in our VGA folder are set for the stock 150 MHz
  // clock (Lab 2's were for 450 MHz), so don't overclock here.
  set_sys_clock_khz(150000, true);

  stdio_init_all();

  // initialize VGA
  initVGA() ;

  // =========== SLIDE POT (ADC, same as Lab 1) =========== //
  adc_init() ;
  adc_gpio_init(POT_PIN) ;
  adc_select_input(POT_MUX) ;

  // =========== BUTTON IRQ =========== //
  gpio_init(BUTTON_PIN) ;
  gpio_set_dir(BUTTON_PIN, GPIO_IN) ;
  gpio_pull_up(BUTTON_PIN) ;
  gpio_set_irq_enabled_with_callback(BUTTON_PIN, GPIO_IRQ_EDGE_FALL, true, &button_irq);
  // ==================================================== //

  spawnBall(&ball) ;

  // add threads
  pt_add_thread(protothread_anim);
  pt_add_thread(protothread_stats);

  // start scheduler
  pt_schedule_start ;
}
