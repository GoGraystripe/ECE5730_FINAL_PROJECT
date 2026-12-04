/**
 * PONG TEST
 *
 * One big boid bouncing around a 640x480 VGA screen. A paddle on the left
 * side is moved up and down with a rotary encoder (same encoder IRQ setup
 * as our Lab 2 boid counter). The ball bounces off the top, right and
 * bottom walls and off the paddle. If it gets past the paddle the score
 * goes up and the ball respawns in the center with a random velocity.
 *
 * Structure follows uart_collision_left: 16-bit fixed point boid,
 * protothreads, animation thread waits on draw_start_signal() each frame,
 * a slow stats thread does the sprintf so the animation thread doesn't.
 *
 * HARDWARE CONNECTIONS
 *  - GPIO 2  ---> Rotary Encoder Push Button (resets score)
 *  - GPIO 16 ---> VGA Hsync
 *  - GPIO 17 ---> VGA Vsync
 *  - GPIO 18 ---> VGA Green lo-bit --> 470 ohm resistor --> VGA_Green
 *  - GPIO 19 ---> VGA Green hi_bit --> 330 ohm resistor --> VGA_Green
 *  - GPIO 20 ---> 330 ohm resistor ---> VGA-Blue
 *  - GPIO 21 ---> 330 ohm resistor ---> VGA-Red
 *  - GPIO 27 ---> Rotary Encoder Channel B ---> 0.1 uF ---> GND (debouncing)
 *  - GPIO 28 ---> Rotary Encoder Channel A ---> 0.1 uF ---> GND (debouncing)
 *  - RP2350 GND ---> VGA-GND
 *
 * RESOURCES USED
 *  - PIO state machines 0, 1, and 2 on PIO instance 0 (VGA)
 *  - DMA channels (2, by claim mechanism) (VGA)
 *  - GPIO IRQ for the encoder + button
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

// === paddle ==========================================================
#define PADDLE_H     (SCREEN_H / 6)     // 1/6 of the screen height = 80 px
#define PADDLE_W     6
#define PADDLE_X     10                 // left edge of the paddle
#define PADDLE_FACE  int_to_pos(PADDLE_X + PADDLE_W)   // the side the ball hits
#define PADDLE_Y_MIN 1
#define PADDLE_Y_MAX (SCREEN_H - 1 - PADDLE_H)

// pixels the paddle moves per encoder click
#define PADDLE_STEP 10

// === GPIO pins (same as Lab 2) =======================================
#define BUTTON_PIN    2
#define ENCODER_A_PIN 28
#define ENCODER_B_PIN 27

// what is a Boid? this is a boid
typedef struct {
  fix11_5  x;
  fix11_5  y;
  fix5_11  vx;
  fix5_11  vy;
} Boid;

Boid ball ;

// paddle top y in pixels -- written by the encoder IRQ, read by animation
volatile int paddle_y = (SCREEN_H - PADDLE_H) / 2 ;

// times the ball got past the paddle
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
  }
  else if (b->y > Y_MAX && b->vy > 0) {
    b->y  = Y_MAX ;
    b->vy = -b->vy ;
  }

  // Right wall
  if (b->x > X_MAX && b->vx > 0) {
    b->x  = X_MAX ;
    b->vx = -b->vx ;
  }

  // Paddle -- did the ball's left edge cross the paddle face this frame?
  if (b->vx < 0 && old_x >= PADDLE_FACE && b->x < PADDLE_FACE) {
    int ball_top = pos_to_int(b->y) ;
    int pad_top  = paddle_y ;
    // any vertical overlap between ball and paddle counts as a hit
    if (ball_top + BALL_SIZE > pad_top && ball_top < pad_top + PADDLE_H) {
      b->x  = PADDLE_FACE ;
      b->vx = -b->vx ;
    }
  }

  // Got all the way past the paddle (fully off the left side) -> score
  if (b->x < int_to_pos(-BALL_SIZE)) {
    score++ ;
    spawnBall(b) ;
  }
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

// Encoder + button IRQ (same idea as Lab 2's rotary_irq).
// Falling edge on A: B high = one way, B low = the other.
// If the paddle moves the wrong way for your encoder, swap the += / -=.
static void rotary_irq(unsigned int gpio, long unsigned int events)
{
  if (gpio == BUTTON_PIN) {
    reset_request = true ;
    return ;
  }

  int y = paddle_y ;
  if (gpio_get(ENCODER_B_PIN)) {
    y += PADDLE_STEP ;   // down the screen
  } else {
    y -= PADDLE_STEP ;   // up the screen
  }
  if (y < PADDLE_Y_MIN) y = PADDLE_Y_MIN ;
  if (y > PADDLE_Y_MAX) y = PADDLE_Y_MAX ;
  paddle_y = y ;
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

  // =========== INITIALIZE GPIO PINS FOR ISR =========== //
  gpio_init(ENCODER_A_PIN) ;
  gpio_init(ENCODER_B_PIN) ;
  gpio_init(BUTTON_PIN) ;

  gpio_set_dir(ENCODER_A_PIN, GPIO_IN) ;
  gpio_set_dir(ENCODER_B_PIN, GPIO_IN) ;
  gpio_set_dir(BUTTON_PIN, GPIO_IN) ;

  gpio_pull_up(ENCODER_A_PIN) ;
  gpio_pull_up(ENCODER_B_PIN) ;
  gpio_pull_up(BUTTON_PIN) ;

  gpio_set_irq_enabled_with_callback(ENCODER_A_PIN, GPIO_IRQ_EDGE_FALL, true, &rotary_irq);
  gpio_set_irq_enabled(BUTTON_PIN, GPIO_IRQ_EDGE_FALL, true) ;
  // ==================================================== //

  spawnBall(&ball) ;

  // add threads
  pt_add_thread(protothread_anim);
  pt_add_thread(protothread_stats);

  // start scheduler
  pt_schedule_start ;
}
