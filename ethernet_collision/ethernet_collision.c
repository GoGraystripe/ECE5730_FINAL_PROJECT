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

// Include WIZnet W5100S driver (same order as WIZnet-PICO-C/examples/pico_to_pico)
#include "port_common.h"
#include "wizchip_conf.h" // wiz_NetInfo, NETINFO_STATIC
#include "wizchip_spi.h"  // wizchip_*_initialize, network_initialize, ...
#include "socket.h"       // socket, sendto, recvfrom, Sn_MR_UDP, getSn_RX_RSR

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
// The shared wall has no border line -- the two screens should look like
// one continuous box -- so balls go right up to the screen edge there.
#if defined(BOARD_A)
// LEFT screen: shared wall is the RIGHT edge
#define X_MIN int_to_pos(1)
#define X_MAX int_to_pos(640 - BALL_SIZE)
#else
// RIGHT screen: shared wall is the LEFT edge
#define X_MIN int_to_pos(0)
#define X_MAX int_to_pos(639 - BALL_SIZE)
#endif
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
#if defined(BOARD_A)
#define ENTRY_X        X_MAX   // LEFT screen: arrivals appear at the right edge
#else
#define ENTRY_X        X_MIN   // RIGHT screen: arrivals appear at the left edge
#endif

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
static uint8_t g_rx_buf[BUF_SIZE + 1];
static char g_last_rx[BUF_SIZE + 1] = "(nothing yet)";
static absolute_time_t g_led_off_at;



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

static void led_flash(void) {
    gpio_put(LED_PIN, 1);
    g_led_off_at = make_timeout_time_ms(FLASH_MS);
}

static void led_update(void) {
    if (time_reached(g_led_off_at)) {
        gpio_put(LED_PIN, 0);
    }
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

// out_q: balls the animation pushed through the shared wall (core 0 anim -> core 1 TX thread)
// in_q : balls from the other board for the pool             (RX -> core 0 anim)
BallQueue out_q ;
BallQueue in_q ;

// how many balls we've sent / received over the link, + bad packets
volatile uint32_t msgs_sent = 0 ;
volatile uint32_t msgs_recv = 0 ;
volatile uint32_t msgs_bad  = 0 ;
volatile uint32_t send_errors = 0 ;   // sendto() returned an error

// how many balls are active in the pool (for the on-screen count)
volatile uint32_t active_count = 0 ;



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

#if defined(BOARD_A)
  // LEFT screen.
  // Left wall -- outer wall on this board, normal bounce
  if (hitLeft(boid->x) && boid->vx < 0) {
    boid->x  = X_MIN ;
    boid->vx = (-boid->vx) ;
  }
  // Right wall -- the SHARED wall on the left board.
  // Hand the ball to the other board. If the out queue is somehow full,
  // just bounce so the ball isn't lost.
  else if (hitRight(boid->x) && boid->vx > 0) {
    BallMsg m = { boid->y, boid->vx, boid->vy } ;
    if (q_push(out, m)) {
      boid->active = false ;
    } else {
      boid->x  = X_MAX ;
      boid->vx = (-boid->vx) ;
    }
  }
#else
  // RIGHT screen.
  // Left wall -- the SHARED wall on the right board.
  // Hand the ball to the other board. If the out queue is somehow full,
  // just bounce so the ball isn't lost.
  if (hitLeft(boid->x) && boid->vx < 0) {
    BallMsg m = { boid->y, boid->vx, boid->vy } ;
    if (q_push(out, m)) {
      boid->active = false ;
    } else {
      boid->x  = X_MIN ;
      boid->vx = (-boid->vx) ;
    }
  }
  // Right wall -- outer wall on this board, normal bounce
  else if (hitRight(boid->x) && boid->vx > 0) {
    boid->x  = X_MAX ;
    boid->vx = (-boid->vx) ;
  }
#endif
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

// Draw the three outer walls. No line on the shared wall.
void drawWalls()
{
  drawHLine(0, 0,   640, WHITE) ;  // top
  drawHLine(0, 479, 640, WHITE) ;  // bottom
#if defined(BOARD_A)
  drawVLine(0,   0, 480, WHITE) ;  // left (LEFT screen's outer wall)
#else
  drawVLine(639, 0, 480, WHITE) ;  // right (RIGHT screen's outer wall)
#endif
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

      // update and draw every active boid in this core's pool
      updatePool(boids_core0, &in_q, &out_q, &active_count) ;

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


// Take balls out of the out queue and send each one as a UDP packet.
static PT_THREAD (protothread_link_tx(struct pt *pt))
{
    // static so they survive yields (protothread locals don't)
    static uint8_t pkt[BUF_SIZE];
    static int     i ;
    BallMsg m ;

    PT_BEGIN(pt);
    while(1) {
      PT_YIELD_UNTIL(pt, out_q.head != out_q.tail) ;
      q_pop(&out_q, &m) ;
      // build the packet
      pkt[0] = (uint8_t)((uint16_t)m.y  >> 8) ;  pkt[1] = (uint8_t)m.y ;
      pkt[2] = (uint8_t)((uint16_t)m.vx >> 8) ;  pkt[3] = (uint8_t)m.vx ;
      pkt[4] = (uint8_t)((uint16_t)m.vy >> 8) ;  pkt[5] = (uint8_t)m.vy ;

      if (sendto(SOCKET_UDP, pkt, 6 ,g_peer_ip,UDP_PORT) < 0) {
        send_errors++;
      }
      msgs_sent++ ;
    }
  PT_END(pt);
} // link tx thread

// Receive ball packets from the other board over UDP and hand each one
// to the animation thread through in_q.
static PT_THREAD (protothread_link_rx(struct pt *pt))
{
  static uint8_t from_ip[4];
  static uint8_t get_rx_pkt[BUF_SIZE];

  static uint16_t from_port;

  PT_BEGIN(pt);
  while(1) {
    PT_YIELD_UNTIL(pt, getSn_RX_RSR(SOCKET_UDP) > 0) ;

    int32_t len = recvfrom(SOCKET_UDP, get_rx_pkt, BUF_SIZE, from_ip, &from_port) ;

    BallMsg m ;
    m.y  = (fix11_5)(((uint16_t)get_rx_pkt[0] << 8) | get_rx_pkt[1]) ;
    m.vx = (fix5_11)(((uint16_t)get_rx_pkt[2] << 8) | get_rx_pkt[3]) ;
    m.vy = (fix5_11)(((uint16_t)get_rx_pkt[4] << 8) | get_rx_pkt[5]) ;

    // keep y on screen no matter what came in
    if (m.y < Y_MIN) m.y = Y_MIN ;
    if (m.y > Y_MAX) m.y = Y_MAX ;

    if ( len == 6){
      if (q_push(&in_q, m) ) {
        msgs_recv++ ;
      }
      else {
        msgs_bad++ ;   // queue full -- ball is lost
      } 
    }
    else {
      msgs_bad++ ;   // queue full -- ball is lost
    }
  }
  PT_END(pt);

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
              (unsigned long)active_count, (unsigned long)msgs_bad) ;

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
  pt_add_thread(protothread_link_rx);
  pt_add_thread(protothread_link_tx);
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

  // Network config below
  gpio_init(LED_PIN);
  gpio_set_dir(LED_PIN, GPIO_OUT);
  gpio_put(LED_PIN, 1); /* solid on until the network is up */
  sleep_ms(3000); /* time to open the serial monitor */
  printf("\n=== Pico-to-Pico full duplex test: board %s ===\n", BOARD_LETTER);
  wizchip_spi_initialize();
  wizchip_cris_initialize();
  wizchip_reset();
  printf("Waiting for Ethernet link (LED stays on until it comes up)...\n");
  wizchip_initialize(); /* blocks until the cable has a link */
  wizchip_check();      /* blocks if the W5100S does not answer */
  network_initialize(g_net_info);
  print_network_information(g_net_info);
  if (socket(SOCKET_UDP, Sn_MR_UDP, UDP_PORT, 0) != SOCKET_UDP) {
        printf("socket() failed\n");
        while (1) {
            tight_loop_contents();
        }
    }
    printf("UDP port %d open, peer is %d.%d.%d.%d\n", UDP_PORT,
           g_peer_ip[0], g_peer_ip[1], g_peer_ip[2], g_peer_ip[3]) ;
  gpio_put(LED_PIN, 0);
  g_led_off_at = get_absolute_time();

  // initialize VGA
  initVGA() ;


  // spawn the starting boids (the rest of the pool starts
  // inactive -- globals are zeroed -- and fills up with arrivals)
  for (int k = 0; k < NUMBER_OF_BOIDS; k++) {
    spawnBoid(&boids_core0[k]) ;
  }

  // start core 1
  multicore_reset_core1();
  multicore_launch_core1(&core1_main);

  // add threads
  pt_add_thread(protothread_anim);
  pt_add_thread(protothread_stats);

  // start scheduler
  pt_schedule_start ;
}
