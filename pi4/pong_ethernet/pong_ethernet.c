#include "VGA/vga16_graphics_v3.h"

// Include standard libraries
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

#include "hardware/adc.h"

#define SCREEN_W 640
#define SCREEN_H 480

#define SPEEDUP_NUM 17
#define MAX_SPEED int_to_vel(12)

// Include Pico libraries
#include "pico/stdlib.h"
#include "pico/multicore.h"
#include "pico/sync.h"

// Include hardware libraries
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

#define FLASH_MS 100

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
#define BALL_SIZE 10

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

// Where a ball that arrives from the other board appears on THIS board:
// right at our shared wall (the right edge on the left board).
#if defined(BOARD_A)
#define ENTRY_X        X_MAX   // LEFT screen: arrivals appear at the right edge
#else
#define ENTRY_X        X_MIN   // RIGHT screen: arrivals appear at the left edge
#endif

// draw the sent/received counts in the top left corner (debugging)
#define SHOW_LINK_STATS 0


// PADDLE
#define PADDLE_H     (SCREEN_H / 6)
#define PADDLE_W     6
#define PADDLE_Y_MIN 1
#define PADDLE_Y_MAX (SCREEN_H - 1 - PADDLE_H)

#if defined(BOARD_A)
#define PADDLE_X     10
#define PADDLE_FACE  int_to_pos(PADDLE_X + PADDLE_W)
#else
#define PADDLE_X     (SCREEN_W - 10 - PADDLE_W)
#define PADDLE_FACE  int_to_pos(PADDLE_X)
#endif
#define PADDLE_HALF (PADDLE_H / 2)
#define MAX_OFFSET  ((PADDLE_H + BALL_SIZE)/2 - 1)

// === GPIO pins ====================================================
#define BUTTON_PIN 2
#define POT_PIN    28
#define POT_MUX    (POT_PIN - 26)
#define ADC_MAX    4095

// paddle top y in pixels -- set from the slide pot every frame
int paddle_y = (SCREEN_H - PADDLE_H) / 2 ;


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
static absolute_time_t g_led_off_at;


typedef struct {
  fix11_5  x;
  fix11_5  y;
  fix5_11  vx;
  fix5_11  vy;
  bool     active;
} Ball;

#if defined(BOARD_A)
Ball ball = {
    .x = int_to_pos(320),
    .y = int_to_pos(240),
    .vx = int_to_vel(3),
    .vy = int_to_vel(1),
    .active = true
};
#else
Ball ball = {
    .active = false
};
#endif
// === ball queues =====================================================
// What actually goes over the wire for one ball. x isn't sent -- the
// receiver always puts it at its own shared wall.
typedef struct {
  fix11_5 y;
  fix5_11 vx;
  fix5_11 vy;
  uint8_t score; 
} BallMsg;

void spawnBall(Ball* b)
{
    b->x = int_to_pos(SCREEN_W / 2);
    b->y = int_to_pos(SCREEN_H / 2);
    b->vx = int_to_vel((rand() % 2) ? 3 : -3);
    b->vy = int_to_vel((rand() % 2) ? 1 : -1);
    b->active = true;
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
static void speedUp(Ball* b)
{
  b->vx = boost(b->vx) ;
  b->vy = boost(b->vy) ;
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


// how many balls we've sent / received over the link, + bad packets
volatile uint32_t msgs_sent = 0 ;
volatile uint32_t msgs_recv = 0 ;
volatile uint32_t msgs_bad  = 0 ;
volatile uint32_t send_errors = 0 ;   // sendto() returned an error


// Statistics display buffers
static char char_buffer_sent[32];
static char char_buffer_recv[32];
static char char_buffer_balls[32];

// Score of the game
static uint8_t my_score = 0;
volatile uint8_t received_score = 0;
static char char_buffer_score[32];

#define Q_SIZE 1   // must be a power of 2
typedef struct {
  BallMsg           buf[Q_SIZE];
  volatile uint32_t head ;   // written by producer only
  volatile uint32_t tail ;   // written by consumer only
} BallQueue;

BallQueue out_q;
BallQueue in_q;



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

void aimFromPaddle(Ball* b) {
    fix11_5 ball_center = pos_to_int(b->y) + BALL_SIZE/2 ;
    fix11_5 paddle_center = paddle_y + PADDLE_HALF ;
    fix11_5 offset = ball_center - paddle_center ;

    // should implement some sort of clamping shere
    if (offset > MAX_OFFSET) offset = MAX_OFFSET ;
    if (offset < -MAX_OFFSET) offset = -MAX_OFFSET ; 

    // steeepnesss
    b->vy = (fix5_11)((abs(b->vx) * offset ) / MAX_OFFSET ) ;


}

void wallsAndEdges(Ball* b, BallQueue* out)
{
    fix11_5 old_x = b->x;

    // Update position
    b->x += vel_to_pos_step(b->vx);
    b->y += vel_to_pos_step(b->vy);

    // Top and bottom walls
    if (b->y < Y_MIN && b->vy < 0) {
        b->y = Y_MIN;
        b->vy = -b->vy;
        speedUp(b);
    }
    else if (b->y > Y_MAX && b->vy > 0) {
        b->y = Y_MAX;
        b->vy = -b->vy;
        speedUp(b);
    }

    // Check vertical overlap with paddle
    int ball_top = pos_to_int(b->y);

    bool overlap =
        ball_top + BALL_SIZE > paddle_y &&
        ball_top < paddle_y + PADDLE_H;

#if defined(BOARD_A)

    // Left paddle collision
    if (b->vx < 0 &&
        old_x >= PADDLE_FACE &&
        b->x <= PADDLE_FACE &&
        overlap) {

        b->x = PADDLE_FACE;
        b->vx = -b->vx;
        aimFromPaddle(b);
        speedUp(b);
    }

    // Outer wall
    if (hitLeft(b->x) && b->vx < 0) {
        spawnBall(b);
        my_score++;
    }

    // Transfer to Board B
    else if (hitRight(b->x) && b->vx > 0) {
        BallMsg m = {b->y, b->vx, b->vy, my_score};

        if (q_push(out, m)) {
            b->active = false;
        }
        else {
            b->x = X_MAX;
            b->vx = -b->vx;
        }
    }

#else

    // Right paddle collision
    fix11_5 ball_width = int_to_pos(BALL_SIZE);

    if (b->vx > 0 &&
        old_x + ball_width <= PADDLE_FACE &&
        b->x + ball_width >= PADDLE_FACE &&
        overlap) {

        b->x = PADDLE_FACE - ball_width;
        aimFromPaddle(b);
        b->vx = -b->vx;
        speedUp(b);
    }

    // Outer wall
    if (hitRight(b->x) && b->vx > 0) {
        spawnBall(b);
        my_score++;
    }

    // Transfer to Board A
    else if (hitLeft(b->x) && b->vx < 0) {
        BallMsg m = {b->y, b->vx, b->vy, my_score};

        if (q_push(out, m)) {
            b->active = false;
        }
        else {
            b->x = X_MIN;
            b->vx = -b->vx;
        }
    }

#endif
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


void spawnIncoming(Ball* ball, BallQueue* in)
{
    BallMsg m;

    if (!ball->active && q_pop(in, &m)) {
        ball->x = ENTRY_X;
        ball->y = m.y;
        ball->vx = m.vx;
        ball->vy = m.vy;
        ball->active = true;
    }
}

void updateBall(Ball* ball, BallQueue* in, BallQueue* out)
{
    spawnIncoming(ball, in);

    if (ball->active) {
        wallsAndEdges(ball, out);

        if (ball->active) {
            drawRect(
                pos_to_int(ball->x),
                pos_to_int(ball->y),
                BALL_SIZE,
                BALL_SIZE,
                WHITE
            );
        }
    }
}

void drawWalls()
{
    drawHLine(0, 0, 640, WHITE);
    drawHLine(0, 479, 640, WHITE);

#if defined(BOARD_A)
    drawVLine(0, 0, 480, WHITE);
#else
    drawVLine(639, 0, 480, WHITE);
#endif
}

// Animation on core 0
static PT_THREAD(protothread_anim(struct pt *pt))
{
    PT_BEGIN(pt);

    while (1) {
        PT_YIELD_UNTIL(pt, draw_start_signal());

        clearLowFrame(0, BLACK);

        // Read potentiometer
        updatePaddle();

        // Update and draw ball
        updateBall(&ball, &in_q, &out_q);

        // Draw paddle
        fillRect(
            PADDLE_X,
            paddle_y,
            PADDLE_W,
            PADDLE_H,
            WHITE
        );

        drawWalls();

        if (SHOW_LINK_STATS) {
            drawTextAscii(10, 20, char_buffer_sent, WHITE, BLACK);
            drawTextAscii(10, 30, char_buffer_recv, WHITE, BLACK);
            drawTextAscii(10, 40, char_buffer_balls, WHITE, BLACK);
        }

        drawTextAscii(10, 10, char_buffer_score, WHITE, BLACK);
    }

    PT_END(pt);
}

static PT_THREAD(protothread_link_tx(struct pt *pt))
{
    static uint8_t pkt[7];
    BallMsg m;

    PT_BEGIN(pt);

    while (1) {
        PT_YIELD_UNTIL(pt, out_q.head != out_q.tail);

        q_pop(&out_q, &m);

        pkt[0] = (uint8_t)((uint16_t)m.y >> 8);
        pkt[1] = (uint8_t)m.y;

        pkt[2] = (uint8_t)((uint16_t)m.vx >> 8);
        pkt[3] = (uint8_t)m.vx;

        pkt[4] = (uint8_t)((uint16_t)m.vy >> 8);
        pkt[5] = (uint8_t)m.vy;

        pkt[6] = m.score;  

        if (sendto(SOCKET_UDP, pkt, 7,
                   g_peer_ip, UDP_PORT) == 7) {
            msgs_sent++;
        }
        else {
            send_errors++;
        }
    }

    PT_END(pt);
}

static PT_THREAD(protothread_link_rx(struct pt *pt))
{
    static uint8_t from_ip[4];
    static uint8_t pkt[BUF_SIZE];
    static uint16_t from_port;

    PT_BEGIN(pt);

    while (1) {
        PT_YIELD_UNTIL(pt, getSn_RX_RSR(SOCKET_UDP) > 0);

        int32_t len = recvfrom(
            SOCKET_UDP,
            pkt,
            BUF_SIZE,
            from_ip,
            &from_port
        );

        if (len != 7) {
            msgs_bad++;
            continue;
        }

        BallMsg m;

        m.y = (fix11_5)(
            ((uint16_t)pkt[0] << 8) | pkt[1]
        );

        m.vx = (fix5_11)(
            ((uint16_t)pkt[2] << 8) | pkt[3]
        );

        m.vy = (fix5_11)(
            ((uint16_t)pkt[4] << 8) | pkt[5]
        );

        m.score = pkt[6];
        received_score = m.score;

        if (m.y < Y_MIN) m.y = Y_MIN;
        if (m.y > Y_MAX) m.y = Y_MAX;

        if (q_push(&in_q, m)) {
            msgs_recv++;
        }
        else {
            msgs_bad++;
        }
    }

    PT_END(pt);
}

void core1_main()
{
    pt_add_thread(protothread_link_rx);
    pt_add_thread(protothread_link_tx);

    pt_schedule_start;
}

static PT_THREAD(protothread_stats(struct pt *pt))
{
    PT_BEGIN(pt);

    while (1) {
        snprintf(char_buffer_sent, sizeof(char_buffer_sent),
                 "Sent: %lu", (unsigned long)msgs_sent);

        snprintf(char_buffer_recv, sizeof(char_buffer_recv),
                 "Recv: %lu", (unsigned long)msgs_recv);

        snprintf(char_buffer_balls, sizeof(char_buffer_balls),
                 "Balls: %d", (int)ball.active);

        snprintf(char_buffer_score, sizeof(char_buffer_score),
                 "Score: %d", (int)(received_score));

        PT_YIELD_usec(100000);
    }

    PT_END(pt);
}

int main()
{
    set_sys_clock_khz(150000, true);

    stdio_init_all();

    // Initialize potentiometer ADC
    adc_init();
    adc_gpio_init(POT_PIN);
    adc_select_input(POT_MUX);

    // Initialize Ethernet
    gpio_init(LED_PIN);
    gpio_set_dir(LED_PIN, GPIO_OUT);
    gpio_put(LED_PIN, 1);

    sleep_ms(3000);

    wizchip_spi_initialize();
    wizchip_cris_initialize();
    wizchip_reset();
    wizchip_initialize();
    wizchip_check();

    network_initialize(g_net_info);
    print_network_information(g_net_info);

    if (socket(SOCKET_UDP, Sn_MR_UDP,
               UDP_PORT, 0) != SOCKET_UDP) {
        printf("socket() failed\n");

        while (1) {
            tight_loop_contents();
        }
    }

    gpio_put(LED_PIN, 0);

    // Initialize VGA
    initVGA();

    // Launch networking core
    multicore_reset_core1();
    multicore_launch_core1(&core1_main);

    pt_add_thread(protothread_anim);
    pt_add_thread(protothread_stats);

    pt_schedule_start;

}