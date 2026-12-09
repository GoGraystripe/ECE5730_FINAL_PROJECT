/**
 * OUTBREAK -- LEFT Pico
 *
 * 2D gas of bouncing balls, full 640x480 VGA screen, structured like our
 * Lab 2 Galton board: 16-bit fixed point boids, one pool per core, both
 * cores update + draw their own pool each frame, protothreads for the rest.
 *
 * This is the LEFT board. Its RIGHT wall is the wall it shares with the
 * right board. When a ball goes through the shared wall we despawn it here
 * and send its (y, vx, vy) to the other board in an 8 byte packet over UART.
 * The other board spawns it at its own shared wall with the same velocity,
 * so the ball looks like it flew from one screen to the next.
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
#include "hardware/irq.h"
#include "hardware/sync.h"

// Include protothreads
#include "pt_cornell_rp2040_v1_4.h"

// === 16-bit fixed point (same as Lab 2) =============================
// fix11_5: position, 11 int bits,  5 frac bits  (range -1024..+1023.97, res 1/32 px)
// fix5_11: velocity,  5 int bits, 11 frac bits  (range -16..+15.9995 px/frame, res 1/2048)
typedef short fix11_5 ;
typedef short fix5_11 ;

#define POS_FRAC 5
#define VEL_FRAC 11

// Configuration for Wiznets
#define SOCKET_UDP 0
#define UDP_PORT 5000
#define BUF_SIZE 64
#define SEND_INTERVAL_MS 100 /* 10 packets/s each way */
#define REPORT_INTERVAL_MS 1000
#define FLASH_MS 100

#ifndef PICO_DEFAULT_LED_PIN
#define PICO_DEFAULT_LED_PIN 25
#endif
#define LED_PIN PICO_DEFAULT_LED_PIN

#if defined(BOARD_A)
#define MY_LAST_OCTET 2
#define PEER_LAST_OCTET 3
#define BOARD_LETTER "A"
#elif defined(BOARD_B)
#define MY_LAST_OCTET 3
#define PEER_LAST_OCTET 2
#define BOARD_LETTER "B"
#else
#error "Define BOARD_A or BOARD_B"
#endif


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
// The shared (right) wall has no border line -- eventually the two screens
// should look like one continuous box -- so balls go right up to x = 639.
#define X_MIN int_to_pos(1)
#define X_MAX int_to_pos(640 - BALL_SIZE)
#define Y_MIN int_to_pos(1)
#define Y_MAX int_to_pos(479 - BALL_SIZE)

// Wall detection
#define hitTop(b)    ((b) < Y_MIN)
#define hitBottom(b) ((b) > Y_MAX)
#define hitLeft(a)   ((a) < X_MIN)
#define hitRight(a)  ((a) > X_MAX)

// Number of boids each core STARTS with (each board starts with 2x this)
#define NUMBER_OF_BOIDS 40

// Balls move between boards, so one pool may have to hold every ball in the
// whole system (2 boards x 2 cores x NUMBER_OF_BOIDS). Inactive slots are
// skipped, so the extra room is cheap.
#define POOL_SIZE (4 * NUMBER_OF_BOIDS)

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

// One ball crossing = one 8 byte packet:
//   [SYNC] [y hi] [y lo] [vx hi] [vx lo] [vy hi] [vy lo] [checksum]
// checksum = XOR of the 6 data bytes. If the checksum is wrong (noise, or
// we started listening in the middle of a packet) the packet is thrown out
// and the receiver waits for the next SYNC byte.
#define PKT_SYNC       0xA5
#define PKT_LEN        8

// Where a ball that arrives from the other board appears on THIS board:
// right at our shared wall (the right edge on the left board).
#define ENTRY_X        X_MAX

// draw the sent/received counts in the top left corner (debugging)
#define SHOW_LINK_STATS 1


// Net information Struct
static wiz_NetInfo g_net_info = {
    .mac = {0x00, 0x08, 0xDC, 0x12, 0x34, MY_LAST_OCTET}, // must differ between the two boards
    .ip = {192, 168, 11, MY_LAST_OCTET},
    .sn = {255, 255, 255, 0},
    .gw = {192, 168, 11, 1},
    .dns = {8, 8, 8, 8},
    .dhcp = NETINFO_STATIC,
};

static uint8_t g_peer_ip[4] = {192, 168, 11, PEER_LAST_OCTET};
static uint8_t g_tx_buf[BUF_SIZE];
static uint8_t g_rx_buf[BUF_SIZE + 1];
static char g_last_rx[BUF_SIZE + 1] = "(nothing yet)";

// what is a Boid? this is a boid
typedef struct {
  fix11_5  x;
  fix11_5  y;
  fix5_11  vx;
  fix5_11  vy;
  bool     active;   // false = sitting unused in the pool, not updated/drawn
} Boid;

// Boid pools - one per core
Boid boids_core0[POOL_SIZE];
Boid boids_core1[POOL_SIZE];

// === ball queues =====================================================
// What actually goes over the wire for one ball. x isn't sent -- the
// receiver always puts it at its own shared wall.
typedef struct {
  fix11_5 y;
  fix5_11 vx;
  fix5_11 vy;
} BallMsg;

// Single-producer / single-consumer ring buffer. Only one side ever writes
// head and only one side ever writes tail, so no lock is needed even when
// producer and consumer are on different cores (or one is an IRQ).
#define Q_SIZE 64   // must be a power of 2
typedef struct {
  BallMsg           buf[Q_SIZE];
  volatile uint32_t head ;   // written by producer only
  volatile uint32_t tail ;   // written by consumer only
} BallQueue;

static bool q_push(BallQueue* q, BallMsg m)
{
  uint32_t h = q->head ;
  if (h - q->tail >= Q_SIZE) return false ;   // full
  q->buf[h & (Q_SIZE - 1)] = m ;
  __dmb() ;                                   // data visible before head moves
  q->head = h + 1 ;
  return true ;
}

static bool q_pop(BallQueue* q, BallMsg* m)
{
  uint32_t t = q->tail ;
  if (q->head == t) return false ;            // empty
  __dmb() ;
  *m = q->buf[t & (Q_SIZE - 1)] ;
  __dmb() ;                                   // done reading before tail moves
  q->tail = t + 1 ;
  return true ;
}

// out_q[c]: balls core c pushed through the shared wall  (core c -> TX thread)
// in_q[c] : balls from the other board for core c's pool (RX IRQ -> core c)
BallQueue out_q[2] ;
BallQueue in_q[2] ;

// how many balls we've sent / received over the link, + bad packets
volatile uint32_t msgs_sent = 0 ;
volatile uint32_t msgs_recv = 0 ;
volatile uint32_t msgs_bad  = 0 ;

// how many balls are active in each pool (for the on-screen count)
volatile uint32_t active_count[2] = {0, 0} ;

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

// Move a boid one frame, then bounce it off any outer wall it went past.
// If it went through the shared wall, despawn it and queue it in out for
// the TX thread to send to the other board.
//
// We only react if the ball is moving INTO the wall (vx > 0 for the right
// wall etc), so a ball sitting past a wall is never handled twice.
void wallsAndEdges(Boid* boid, BallQueue* out)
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

  // Left wall -- outer wall on this board, normal bounce
  if (hitLeft(boid->x) && boid->vx < 0) {
    boid->x  = X_MIN ;
    boid->vx = (-boid->vx) ;
  }
  // Right wall -- the SHARED wall on the left board.
  // Hand the ball to the other board. (On the right board this is the
  // left wall branch.) If the out queue is somehow full, just bounce so
  // the ball isn't lost.
  else if (hitRight(boid->x) && boid->vx > 0) {
    BallMsg m = { boid->y, boid->vx, boid->vy } ;
    if (q_push(out, m)) {
      boid->active = false ;
    } else {
      boid->x  = X_MAX ;
      boid->vx = (-boid->vx) ;
    }
  }
}

// Spawn every ball waiting in in into a free slot of pool. A ball that
// doesn't fit stays in the queue for next frame (can't happen with
// POOL_SIZE = every ball in the system, but just in case).
void spawnIncoming(Boid* pool, BallQueue* in)
{
  int k = 0 ;
  while (in->head != in->tail) {
    while (k < POOL_SIZE && pool[k].active) k++ ;
    if (k == POOL_SIZE) return ;              // pool full, try next frame
    BallMsg m ;
    q_pop(in, &m) ;
    pool[k].x  = ENTRY_X ;
    pool[k].y  = m.y ;
    pool[k].vx = m.vx ;
    pool[k].vy = m.vy ;
    pool[k].active = true ;
  }
}

// spawn new arrivals, then update + draw every active boid in one pool
void updatePool(Boid* pool, BallQueue* in, BallQueue* out, volatile uint32_t* count)
{
  spawnIncoming(pool, in) ;

  uint32_t n = 0 ;
  for (int k = 0; k < POOL_SIZE; k++) {
    if (pool[k].active) {
      wallsAndEdges(&pool[k], out) ;
      if (pool[k].active) {   // might have just left through the shared wall
        drawRect(pos_to_int(pool[k].x), pos_to_int(pool[k].y), BALL_SIZE, BALL_SIZE, WHITE) ;
        n++ ;
      }
    }
  }
  *count = n ;
}

// Draw the three outer walls. No line on the shared (right) wall.
void drawWalls()
{
  drawHLine(0, 0,   640, WHITE) ;  // top
  drawHLine(0, 479, 640, WHITE) ;  // bottom
  drawVLine(0, 0,   480, WHITE) ;  // left
}

static char char_buffer_sent[24] ;
static char char_buffer_recv[24] ;
static char char_buffer_balls[24] ;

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
      updatePool(boids_core0, &in_q[0], &out_q[0], &active_count[0]) ;

      drawWalls() ;

      if (SHOW_LINK_STATS) {
        drawTextAscii(10, 10, char_buffer_sent, WHITE, BLACK) ;
        drawTextAscii(10, 20, char_buffer_recv, WHITE, BLACK) ;
        drawTextAscii(10, 30, char_buffer_balls, WHITE, BLACK) ;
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
      updatePool(boids_core1, &in_q[1], &out_q[1], &active_count[1]) ;
      // NEVER exit while
    } // END WHILE(1)
  PT_END(pt);
} // animation thread

// Take balls out of both cores' out queues and send each one as a packet.
// Waits for room in the UART TX FIFO byte by byte, so it never blocks the
// other threads.
static PT_THREAD (protothread_link_tx(struct pt *pt))
{
    // static so they survive yields (protothread locals don't)
    static uint8_t pkt[PKT_LEN] ;
    static int     i ;
    static int     next_core = 0 ;
    BallMsg m ;

    PT_BEGIN(pt);
    while(1) {
      // wait for a ball from either core (alternate so neither starves)
      PT_YIELD_UNTIL(pt, out_q[0].head != out_q[0].tail ||
                         out_q[1].head != out_q[1].tail) ;
      if (!q_pop(&out_q[next_core], &m)) {
        q_pop(&out_q[next_core ^ 1], &m) ;
      }
      next_core ^= 1 ;

      // build the packet
      pkt[0] = PKT_SYNC ;
      pkt[1] = (uint8_t)((uint16_t)m.y  >> 8) ;  pkt[2] = (uint8_t)m.y ;
      pkt[3] = (uint8_t)((uint16_t)m.vx >> 8) ;  pkt[4] = (uint8_t)m.vx ;
      pkt[5] = (uint8_t)((uint16_t)m.vy >> 8) ;  pkt[6] = (uint8_t)m.vy ;
      pkt[7] = pkt[1] ^ pkt[2] ^ pkt[3] ^ pkt[4] ^ pkt[5] ^ pkt[6] ;

      for (i = 0; i < PKT_LEN; i++) {
        PT_YIELD_UNTIL(pt, uart_is_writable(LINK_UART)) ;
        uart_putc_raw(LINK_UART, pkt[i]) ;
      }
      msgs_sent++ ;
    }
  PT_END(pt);
} // link tx thread

// UART RX interrupt: pull bytes out of the FIFO as soon as they arrive
// (the animation thread doesn't yield for a whole frame, so a polling thread
// could let the 32 byte FIFO overflow) and put together packets. Each good
// packet becomes a ball in one of the cores' in queues.
void on_link_rx(void)
{
  static uint8_t pkt[PKT_LEN] ;
  static int     idx = 0 ;
  static int     next_core = 0 ;

  while (uart_is_readable(LINK_UART)) {
    uint8_t c = uart_getc(LINK_UART) ;

    // wait for the start of a packet
    if (idx == 0 && c != PKT_SYNC) continue ;
    pkt[idx++] = c ;
    if (idx < PKT_LEN) continue ;
    idx = 0 ;

    uint8_t sum = pkt[1] ^ pkt[2] ^ pkt[3] ^ pkt[4] ^ pkt[5] ^ pkt[6] ;
    if (sum != pkt[7]) { msgs_bad++ ; continue ; }

    BallMsg m ;
    m.y  = (fix11_5)(((uint16_t)pkt[1] << 8) | pkt[2]) ;
    m.vx = (fix5_11)(((uint16_t)pkt[3] << 8) | pkt[4]) ;
    m.vy = (fix5_11)(((uint16_t)pkt[5] << 8) | pkt[6]) ;

    // keep y on screen no matter what came in
    if (m.y < Y_MIN) m.y = Y_MIN ;
    if (m.y > Y_MAX) m.y = Y_MAX ;

    // spread arrivals over both cores; if one queue is full use the other
    if (q_push(&in_q[next_core], m) || q_push(&in_q[next_core ^ 1], m)) {
      msgs_recv++ ;
    } else {
      msgs_bad++ ;   // both full -- ball is lost
    }
    next_core ^= 1 ;
  }
}

// Update the text for the stats every 100 ms (like Lab 2's stupid thread,
// so the animation thread isn't doing sprintf every frame)
static PT_THREAD (protothread_stats(struct pt *pt))
{
    static uint32_t last_sent = 0, last_recv = 0 ;

    PT_BEGIN(pt);
    while(1) {
      sprintf(char_buffer_sent, "SENT: %lu", (unsigned long)msgs_sent) ;
      sprintf(char_buffer_recv, "RECV: %lu", (unsigned long)msgs_recv) ;
      sprintf(char_buffer_balls, "BALLS: %lu  BAD: %lu",
              (unsigned long)(active_count[0] + active_count[1]), (unsigned long)msgs_bad) ;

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

  // RX interrupt on core 0 -- fires whenever bytes arrive
  irq_set_exclusive_handler(UART1_IRQ, on_link_rx) ;
  irq_set_enabled(UART1_IRQ, true) ;
  uart_set_irq_enables(LINK_UART, true, false) ;

  // spawn the starting boids in both pools (the rest of each pool starts
  // inactive -- globals are zeroed -- and fills up with arrivals)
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
  pt_add_thread(protothread_stats);

  // start scheduler
  pt_schedule_start ;
}
