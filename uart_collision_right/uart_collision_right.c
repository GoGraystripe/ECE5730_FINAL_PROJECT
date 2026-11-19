/**
 * OUTBREAK -- RIGHT Pico
 *
 * 2D gas of bouncing balls, full 640x480 VGA screen, structured like our
 * Lab 2 Galton board: 16-bit fixed point boids, one pool per core, both
 * cores update + draw their own pool each frame, protothreads for the rest.
 *
 * This is the RIGHT board. Its LEFT wall is the wall it shares with the
 * left board (mirror image of ../uart_collision_left). Every time a ball hits the shared wall we send one byte over
 * UART. When the other board sends us that byte we blink the onboard LED.
 * The ball still bounces for now (crossing over comes later).
 *
 * Old event-driven physics version is saved as ../pi3/pi3.c
 *
 * HARDWARE CONNECTIONS
 *  - GPIO 4  ---> UART1 TX ---> other Pico's GPIO 5
 *  - GPIO 5  ---> UART1 RX <--- other Pico's GPIO 4
 *  - GND     ---> other Pico's GND (must share ground!)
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
 *  - UART1 for the Pico-to-Pico link
 *  - (uart0 is left alone, the protothreads header uses it for its serial threads)
 */

// Include the VGA grahics
#include "VGA/vga16_graphics_v3.h"

// Include standard libraries
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <stdint.h>

// Include Pico libraries
#include "pico/stdlib.h"
#include "pico/multicore.h"
#include "pico/sync.h"
#include "pico/rand.h"

// Include hardware libraries
#include "hardware/uart.h"
#include "hardware/clocks.h"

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

// === screen + ball sizes ============================================
// Balls are drawn as BALL_SIZE x BALL_SIZE squares with (x,y) as the top
// left corner, so the ball's right edge is at x + BALL_SIZE - 1.
#define BALL_SIZE 2

// Outer walls get a 1 px white border line, so keep balls just inside it.
// The shared (left) wall has no border line -- eventually the two screens
// should look like one continuous box -- so balls go right up to x = 0.
#define X_MIN int_to_pos(0)
#define X_MAX int_to_pos(639 - BALL_SIZE)
#define Y_MIN int_to_pos(1)
#define Y_MAX int_to_pos(479 - BALL_SIZE)

// Wall detection
#define hitTop(b)    ((b) < Y_MIN)
#define hitBottom(b) ((b) > Y_MAX)
#define hitLeft(a)   ((a) < X_MIN)
#define hitRight(a)  ((a) > X_MAX)

// Number of boids in each core's pool (total on screen = 2x this)
#define NUMBER_OF_BOIDS 40

// Max starting speed in each direction, raw fix5_11.
// 4096 / 2048 = 2 px/frame, so each of vx, vy starts in -2..+2 px/frame
#define MAX_START_VEL 4096

// === UART link =======================================================
// NOTE: don't call this UART_ID, the protothreads header already uses
// UART_ID (= uart0) for its own serial threads.
#define LINK_UART      uart1
#define LINK_BAUD      115200
#define LINK_TX_PIN    4
#define LINK_RX_PIN    5

// The one-byte message we send when a ball hits the shared wall.
// 0b00011011 -- it's just a number, any byte works as long as both
// boards agree on it.
#define MSG_WALL_HIT   0x1B

// onboard led + how long one blink lasts
#define LED_PIN        PICO_DEFAULT_LED_PIN
#define BLINK_US       50000

// draw the sent/received counts in the top left corner (debugging)
#define SHOW_LINK_STATS 1

// what is a Boid? this is a boid
typedef struct {
  fix11_5  x;
  fix11_5  y;
  fix5_11  vx;
  fix5_11  vy;
  bool     active;   // false = sitting unused in the pool, not updated/drawn
} Boid;

// Boid pools - one per core
Boid boids_core0[NUMBER_OF_BOIDS];
Boid boids_core1[NUMBER_OF_BOIDS];

// Shared wall hit counters, one per core. Each core only ever writes its
// own counter, so we don't need a lock. The TX thread reads both.
volatile uint32_t shared_wall_hits[2] = {0, 0} ;

// how many messages we've sent / received over the link
volatile uint32_t msgs_sent = 0 ;
volatile uint32_t msgs_recv = 0 ;

// Lets core 0 tell core 1 the frame is cleared and it can start drawing
semaphore_t draw_semaphore ;

// Create a boid at a random spot moving in a random direction
void spawnBoid(Boid* b)
{
  b->x = X_MIN + (fix11_5)(get_rand_32() % (uint32_t)(X_MAX - X_MIN)) ;
  b->y = Y_MIN + (fix11_5)(get_rand_32() % (uint32_t)(Y_MAX - Y_MIN)) ;

  b->vx = (fix5_11)((int32_t)(get_rand_32() % (2 * MAX_START_VEL + 1)) - MAX_START_VEL) ;
  b->vy = (fix5_11)((int32_t)(get_rand_32() % (2 * MAX_START_VEL + 1)) - MAX_START_VEL) ;

  b->active = true ;
}

// Move a boid one frame, then bounce it off any wall it went past.
// hits points at this core's shared wall counter.
//
// We only bounce if the ball is moving INTO the wall (vx > 0 for the right
// wall etc). That way one hit can never get counted twice, even if the
// ball is still past the wall on the next frame.
void wallsAndEdges(Boid* boid, volatile uint32_t* hits)
{
  // Update position using velocity (vel is Q5.11, pos is Q11.5)
  boid->x = boid->x + vel_to_pos_step(boid->vx) ;
  boid->y = boid->y + vel_to_pos_step(boid->vy) ;

  // Top and bottom walls -- normal bounce
  if (hitTop(boid->y) && boid->vy < 0) {
    boid->y  = Y_MIN ;
    boid->vy = (-boid->vy) ;
  }
  else if (hitBottom(boid->y) && boid->vy > 0) {
    boid->y  = Y_MAX ;
    boid->vy = (-boid->vy) ;
  }

  // Left wall -- the SHARED wall on the right board.
  // Still a normal bounce for now, but count it so the TX thread sends a
  // message. (On the left board this is the right wall branch.)
  if (hitLeft(boid->x) && boid->vx < 0) {
    boid->x  = X_MIN ;
    boid->vx = (-boid->vx) ;
    (*hits)++ ;
  }
  // Right wall -- outer wall on this board, normal bounce
  else if (hitRight(boid->x) && boid->vx > 0) {
    boid->x  = X_MAX ;
    boid->vx = (-boid->vx) ;
  }
}

// update + draw every active boid in one pool
void updatePool(Boid* pool, volatile uint32_t* hits)
{
  for (int k = 0; k < NUMBER_OF_BOIDS; k++) {
    if (pool[k].active) {
      wallsAndEdges(&pool[k], hits) ;
      drawRect(pos_to_int(pool[k].x), pos_to_int(pool[k].y), BALL_SIZE, BALL_SIZE, WHITE) ;
    }
  }
}

// Draw the three outer walls. No line on the shared (left) wall.
void drawWalls()
{
  drawHLine(0,   0,   640, WHITE) ;  // top
  drawHLine(0,   479, 640, WHITE) ;  // bottom
  drawVLine(639, 0,   480, WHITE) ;  // right
}

static char char_buffer_sent[24] ;
static char char_buffer_recv[24] ;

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
      // Signal core 1 that it can start drawing
      PT_SEM_SDK_SIGNAL(pt, &draw_semaphore) ;

      // update and draw every active boid in this core's pool
      updatePool(boids_core0, &shared_wall_hits[0]) ;

      drawWalls() ;

      if (SHOW_LINK_STATS) {
        drawTextAscii(10, 10, char_buffer_sent, WHITE, BLACK) ;
        drawTextAscii(10, 20, char_buffer_recv, WHITE, BLACK) ;
      }

      // NEVER exit while
    } // END WHILE(1)
  PT_END(pt);
} // animation thread

// Animation on core 1
static PT_THREAD (protothread_anim1(struct pt *pt))
{
    // Mark beginning of thread
    PT_BEGIN(pt);
    while(1) {
      // Wait for the signal from core 0
      PT_SEM_SDK_WAIT(pt, &draw_semaphore) ;
      // update and draw every active boid in this core's pool
      updatePool(boids_core1, &shared_wall_hits[1]) ;
      // NEVER exit while
    } // END WHILE(1)
  PT_END(pt);
} // animation thread

// Send one MSG_WALL_HIT byte for every shared wall hit we haven't sent yet.
// Only sends when the UART has room, so it never blocks the other threads.
// (unsigned subtraction/compare still works when the counters wrap)
static PT_THREAD (protothread_link_tx(struct pt *pt))
{
    PT_BEGIN(pt);
    while(1) {
      PT_YIELD_UNTIL(pt, (shared_wall_hits[0] + shared_wall_hits[1]) != msgs_sent
                         && uart_is_writable(LINK_UART)) ;
      uart_putc_raw(LINK_UART, MSG_WALL_HIT) ;
      msgs_sent++ ;
    }
  PT_END(pt);
} // link tx thread

// Wait for a byte from the other board. If it's MSG_WALL_HIT, blink the LED.
// Anything else (noise when the other board resets, etc.) gets ignored.
// Bytes that show up during a blink wait in the 32 byte RX FIFO, so each
// hit still gets its own blink.
static PT_THREAD (protothread_link_rx(struct pt *pt))
{
    // static so it survives the yield (protothread locals don't)
    static uint8_t rx_byte ;

    PT_BEGIN(pt);
    while(1) {
      PT_YIELD_UNTIL(pt, uart_is_readable(LINK_UART)) ;
      rx_byte = uart_getc(LINK_UART) ;

      if (rx_byte == MSG_WALL_HIT) {
        msgs_recv++ ;
        gpio_put(LED_PIN, 1) ;
        PT_YIELD_usec(BLINK_US) ;
        gpio_put(LED_PIN, 0) ;
      }
    }
  PT_END(pt);
} // link rx thread

// Update the text for the stats every 100 ms (like Lab 2's stupid thread,
// so the animation thread isn't doing sprintf every frame)
static PT_THREAD (protothread_stats(struct pt *pt))
{
    static uint32_t last_sent = 0, last_recv = 0 ;

    PT_BEGIN(pt);
    while(1) {
      sprintf(char_buffer_sent, "SENT: %lu", (unsigned long)msgs_sent) ;
      sprintf(char_buffer_recv, "RECV: %lu", (unsigned long)msgs_recv) ;

      // also print over USB, but only when something changed
      if (msgs_sent != last_sent || msgs_recv != last_recv) {
        printf("sent %lu  recv %lu\n", (unsigned long)msgs_sent, (unsigned long)msgs_recv) ;
        last_sent = msgs_sent ;
        last_recv = msgs_recv ;
      }

      PT_YIELD_usec(100000) ;
    }
  PT_END(pt);
} // stats thread

// ========================================
// === core 1 main -- started in main below
// ========================================
void core1_main(){
  // Add animation thread
  pt_add_thread(protothread_anim1);
  // Start the scheduler
  pt_schedule_start ;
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

  // UART link to the other Pico (same setup as pico_uart_test0)
  uart_init(LINK_UART, LINK_BAUD) ;
  gpio_set_function(LINK_TX_PIN, GPIO_FUNC_UART) ;
  gpio_set_function(LINK_RX_PIN, GPIO_FUNC_UART) ;

  // onboard LED
  gpio_init(LED_PIN) ;
  gpio_set_dir(LED_PIN, GPIO_OUT) ;
  gpio_put(LED_PIN, 0) ;

  // spawn every boid in both pools
  for (int k = 0; k < NUMBER_OF_BOIDS; k++) {
    spawnBoid(&boids_core0[k]) ;
    spawnBoid(&boids_core1[k]) ;
  }

  // Initialize the semaphore
  // Arguments: pointer to sem, initial count, max count
  sem_init(&draw_semaphore, 0, 1) ;

  // start core 1
  multicore_reset_core1();
  multicore_launch_core1(&core1_main);

  // add threads
  pt_add_thread(protothread_anim);
  pt_add_thread(protothread_link_tx);
  pt_add_thread(protothread_link_rx);
  pt_add_thread(protothread_stats);

  // start scheduler
  pt_schedule_start ;
}
