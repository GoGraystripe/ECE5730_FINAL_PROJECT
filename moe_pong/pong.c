/* pong.c -- the two game boards, built from Spencer's pi4/pong_ethernet.c.
 *
 *   pong_human  (BOARD_A, ROLE_HUMAN): left screen, pot paddle, ID 2
 *   pong_ai     (BOARD_B, ROLE_AI):    right screen, MoE paddle, ID 3
 *
 * Spencer's physics (spawnBall, boost, speedUp, aimFromPaddle,
 * wallsAndEdges, updatePaddle, spawnIncoming) is unchanged; the model was
 * trained on exactly this code (main @ 53405c5). What's new:
 *   - Human Pico sends its state every frame (port 5001) so the AI can see
 *     the ball and the human paddle on the other screen.
 *   - AI Pico moves its paddle with the MoE (ai.c) instead of a pot, and
 *     talks to the expert boards (port 5002).
 *   - The ball is coloured by the expert in charge, on both screens.
 *   - One USB-serial STAT line per second for METRICS.md.
 *
 * Core 0: game, drawing, MoE. Core 1: all W5100S traffic.
 */
#include "VGA/vga16_graphics_v3.h"

// Include standard libraries
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <stdint.h>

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
#include "wizchip_conf.h"
#include "wizchip_spi.h"
#include "socket.h"

// Include protothreads
#include "pt_cornell_rp2040_v1_4.h"

#include "netlink.h"
#include "policy.h"
#include "protocol.h"

#if defined(ROLE_AI)
#include "ai.h"
#include "moe_weights.h"   // MOE_MOVE_FAST_Q5 / MOE_MOVE_SLOW_Q5
#endif

#define FLASH_MS 100

// === 16-bit fixed point (same as Lab 2) =============================
// fix11_5: position, 11 int bits,  5 frac bits  (range -1024..+1023.97, res 1/32 px)
// fix5_11: velocity,  5 int bits, 11 frac bits  (range -16..+15.9995 px/frame, res 1/2048)
typedef short fix11_5 ;
typedef short fix5_11 ;

#define POS_FRAC 5
#define VEL_FRAC 11

#define SOCKET_UDP SOCK_BALL
#define UDP_PORT   PORT_BALL
#define BUF_SIZE 64

#ifndef PICO_DEFAULT_LED_PIN
#define PICO_DEFAULT_LED_PIN 25
#endif
#define LED_PIN PICO_DEFAULT_LED_PIN

#if defined(BOARD_A) && defined(ROLE_HUMAN)
#define MY_LAST_OCTET   ID_HUMAN
#define PEER_LAST_OCTET ID_AI
#define BOARD_LETTER "HUMAN"
#elif defined(BOARD_B) && defined(ROLE_AI)
#define MY_LAST_OCTET   ID_AI
#define PEER_LAST_OCTET ID_HUMAN
#define BOARD_LETTER "AI"
#else
#error "Build with BOARD_A+ROLE_HUMAN or BOARD_B+ROLE_AI"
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
#define MAX_OFFSET  ((PADDLE_H + BALL_SIZE)/2 - 1)   // = 44, same as training

// === GPIO pins ====================================================
#define BUTTON_PIN 2
#define POT_PIN    28
#define POT_MUX    (POT_PIN - 26)
#define ADC_MAX    4095

// paddle top y in pixels -- pot (human) or MoE (AI) sets it every frame
int paddle_y = (SCREEN_H - PADDLE_H) / 2 ;

static uint8_t g_peer_ip[4];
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

// Score of the game: my_score counts the balls that got past MY paddle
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


#if defined(ROLE_HUMAN)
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
#endif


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

// Spencer's updateBall with the drawing moved out (drawBall), so the ball
// can be coloured by the expert the AI picks after the physics step.
void updateBall(Ball* ball, BallQueue* in, BallQueue* out)
{
    spawnIncoming(ball, in);

    if (ball->active) {
        wallsAndEdges(ball, out);
    }
}

// Expert colours: E0 red, E1 yellow, E2 cyan. White = no AI info.
static char expert_colour(int cur)
{
    switch (cur) {
    case 0:  return RED;
    case 1:  return YELLOW;
    case 2:  return CYAN;
    default: return WHITE;
    }
}

static void drawBall(const Ball* b, char colour, bool outline)
{
    if (!b->active) return;
    short x = (short)pos_to_int(b->x), y = (short)pos_to_int(b->y);
    fillRect(x, y, BALL_SIZE, BALL_SIZE, colour);
    if (outline)   // this frame's expert came from the local fallback
        drawRect(x - 2, y - 2, BALL_SIZE + 4, BALL_SIZE + 4, WHITE);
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

// === shared with core 1 ================================================
Mailbox g_state_mbox;    // HUMAN: core 0 -> core 1 (send)    AI: core 1 -> core 0 (received)
Mailbox g_status_mbox;   // AI:    core 0 -> core 1 (send)    HUMAN: core 1 -> core 0 (received)

volatile uint32_t state_pkts = 0, state_gaps = 0, state_bad = 0, state_senderr = 0;
volatile uint32_t status_pkts = 0, status_bad = 0, status_senderr = 0;

static uint32_t frame_no = 0;

#if defined(ROLE_AI)
// AI paddle top in Q.5, moved by the MoE. Same start, step sizes and
// limits as the training env (ml/pongml/split/env.py Arena.step).
static int32_t ai_q5 = ((SCREEN_H - PADDLE_H) / 2) << POS_FRAC;
static int     ai_next_move = 2;     // stay
static int     ai_cur = -1;
static bool    ai_fallback = false;
static uint32_t dead_reckon_frames = 0;

static const int32_t MOVE_DQ5[5] = {
    -MOE_MOVE_FAST_Q5, -MOE_MOVE_SLOW_Q5, 0, MOE_MOVE_SLOW_Q5, MOE_MOVE_FAST_Q5
};

static void applyAiMove(void)
{
    ai_q5 += MOVE_DQ5[ai_next_move];
    if (ai_q5 < (PADDLE_Y_MIN << POS_FRAC)) ai_q5 = PADDLE_Y_MIN << POS_FRAC;
    if (ai_q5 > (PADDLE_Y_MAX << POS_FRAC)) ai_q5 = PADDLE_Y_MAX << POS_FRAC;
    paddle_y = (int)(ai_q5 >> POS_FRAC);
}

// Build the full-field (1280 px) ball state the model expects and run it.
static void runAi(bool served)
{
    static StateMsg st = { .paddle_y = (SCREEN_H - PADDLE_H) / 2 };
    static uint32_t st_seen = 0;
    static int32_t fx, fy, fvx, fvy;   // last ball state fed to the model
    static bool have = false;
    bool st_new = false;

    if (mbox_has_new(&g_state_mbox, st_seen)) {
        st_seen = mbox_read(&g_state_mbox, &st, sizeof(st));
        st_new = true;
    }

    int serve = 0;
    if (ball.active) {
        // on my screen: full-field x = 640 px + my x (Q.5, needs 32 bits: up to 40960)
        fx = ((int32_t)SCREEN_W << POS_FRAC) + ball.x;
        fy = ball.y;
        fvx = ball.vx;
        fvy = ball.vy;
        serve = served;
        have = true;
    } else if (st_new && (st.flags & STATE_F_ON_SCREEN)) {
        // on the human screen: its x is already full-field
        fx = st.x;
        fy = st.y;
        fvx = st.vx;
        fvy = st.vy;
        serve = (st.flags & STATE_F_SERVE) != 0;
        have = true;
    } else if (have) {
        // no fresh position (between screens, or a lost/late packet): dead-reckon
        fx += (fvx + (1 << (VEL_FRAC - POS_FRAC - 1))) >> (VEL_FRAC - POS_FRAC);
        fy += (fvy + (1 << (VEL_FRAC - POS_FRAC - 1))) >> (VEL_FRAC - POS_FRAC);
        if (fy < Y_MIN) fy = Y_MIN;
        if (fy > Y_MAX) fy = Y_MAX;
        dead_reckon_frames++;
    } else {
        return;   // nothing known about the ball yet (boot, before the first state)
    }

    AiIn in = {
        .x_q5 = fx, .y_q5 = fy, .vx_q11 = fvx, .vy_q11 = fvy,
        .serve = serve,
        .human_top_px = st.paddle_y,
        .ai_top_px = paddle_y,
    };
    AiOut out;
    ai_step(&in, &out);
    ai_next_move = out.move;
    ai_cur = out.cur;
    ai_fallback = out.fallback;

    static StatusMsg sm;
    sm.seq++;
    sm.cur = (uint8_t)out.cur;
    sm.flags = out.fallback ? STATUS_F_FALLBACK : 0;
    mbox_write(&g_status_mbox, &sm, sizeof(sm));
}

static void drawLegend(void)
{
    drawTextAscii(470, 420, "E0  0 bounces",   RED,    BLACK);
    drawTextAscii(470, 432, "E1  1 bounce",    YELLOW, BLACK);
    drawTextAscii(470, 444, "E2  2-3 bounces", CYAN,   BLACK);
    drawTextAscii(470, 456, "box = fallback",  WHITE,  BLACK);
}
#endif

#if defined(ROLE_HUMAN)
static StatusMsg g_status;
static uint32_t  g_status_seen = 0;
static uint32_t  g_status_frame = 0;
static bool      g_have_status = false;

static void publishState(bool served)
{
    static StateMsg sm;
    sm.seq++;
    sm.flags = (ball.active ? STATE_F_ON_SCREEN : 0) | (served ? STATE_F_SERVE : 0);
    sm.x = ball.x;
    sm.y = ball.y;
    sm.vx = ball.vx;
    sm.vy = ball.vy;
    sm.paddle_y = (uint16_t)paddle_y;
    mbox_write(&g_state_mbox, &sm, sizeof(sm));
}
#endif

// Animation on core 0
static PT_THREAD(protothread_anim(struct pt *pt))
{
    PT_BEGIN(pt);

    while (1) {
        PT_YIELD_UNTIL(pt, draw_start_signal());

        clearLowFrame(0, BLACK);
        frame_no++;

#if defined(ROLE_HUMAN)
        // Read potentiometer
        updatePaddle();
#else
        // Apply the move the model picked last frame (as in training)
        applyAiMove();
#endif

        // Ball physics, and what happened this frame
        bool    had_ball = ball.active;
        fix5_11 vx_before = ball.vx;
        uint8_t score_before = my_score;

        updateBall(&ball, &in_q, &out_q);

        bool served = (my_score != score_before) || frame_no == 1;

#if defined(ROLE_AI)
        int cur_before = ai_cur;
        if (my_score != score_before)
            ai_note_ai_miss(cur_before);
        else if (had_ball && ball.active && vx_before > 0 && ball.vx < 0)
            ai_note_ai_hit(cur_before);

        runAi(served);
        drawBall(&ball, expert_colour(ai_cur), ai_fallback);
        drawLegend();
#else
        publishState(served);

        if (mbox_has_new(&g_status_mbox, g_status_seen)) {
            g_status_seen = mbox_read(&g_status_mbox, &g_status, sizeof(g_status));
            g_status_frame = frame_no;
            g_have_status = true;
        }
        bool fresh = g_have_status && (frame_no - g_status_frame) <= STATUS_FRESH_FRAMES;
        drawBall(&ball, fresh ? expert_colour(g_status.cur) : WHITE,
                 fresh && (g_status.flags & STATUS_F_FALLBACK));
#endif

        // Draw paddle
        fillRect(
            PADDLE_X,
            paddle_y,
            PADDLE_W,
            PADDLE_H,
            WHITE
        );

        drawWalls();

        drawTextAscii(10, 10, char_buffer_score, WHITE, BLACK);
    }

    PT_END(pt);
}

// === core 1: ball handover, port 5000 (Spencer's) =======================
static PT_THREAD(protothread_link_tx(struct pt *pt))
{
    static uint8_t pkt[BALL_PKT_LEN];
    static BallMsg m;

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

        if (sendto(SOCKET_UDP, pkt, BALL_PKT_LEN,
                   g_peer_ip, UDP_PORT) == BALL_PKT_LEN) {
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

        if (len != BALL_PKT_LEN) {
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
            led_flash();
        }
        else {
            msgs_bad++;
        }
    }

    PT_END(pt);
}

#if defined(ROLE_HUMAN)
// === core 1, Human: state out, status in (port 5001) ====================
static PT_THREAD(protothread_state_tx(struct pt *pt))
{
    static uint32_t seen = 0;
    static StateMsg sm;
    static uint8_t pkt[STATE_PKT_LEN];
    static uint8_t ai_ip[4];

    PT_BEGIN(pt);
    net_ip(ID_AI, ai_ip);

    while (1) {
        PT_YIELD_UNTIL(pt, mbox_has_new(&g_state_mbox, seen));
        seen = mbox_read(&g_state_mbox, &sm, sizeof(sm));
        state_pack(&sm, pkt);
        if (sendto(SOCK_STATE, pkt, STATE_PKT_LEN, ai_ip, PORT_STATE) == STATE_PKT_LEN)
            state_pkts++;
        else
            state_senderr++;
    }

    PT_END(pt);
}

static PT_THREAD(protothread_status_rx(struct pt *pt))
{
    static uint8_t pkt[BUF_SIZE];
    static uint8_t from_ip[4];
    static uint16_t from_port;
    static StatusMsg sm;

    PT_BEGIN(pt);

    while (1) {
        PT_YIELD_UNTIL(pt, getSn_RX_RSR(SOCK_STATE) > 0);
        int32_t len = recvfrom(SOCK_STATE, pkt, BUF_SIZE, from_ip, &from_port);
        if (len != STATUS_PKT_LEN) {
            status_bad++;
            continue;
        }
        status_unpack(pkt, &sm);
        mbox_write(&g_status_mbox, &sm, sizeof(sm));
        status_pkts++;
    }

    PT_END(pt);
}
#endif

#if defined(ROLE_AI)
// === core 1, AI: state in, status out (port 5001) =======================
static PT_THREAD(protothread_state_rx(struct pt *pt))
{
    static uint8_t pkt[BUF_SIZE];
    static uint8_t from_ip[4];
    static uint16_t from_port;
    static StateMsg m, newest;
    static uint16_t last_seq;
    static bool have_seq = false;
    static bool got;

    PT_BEGIN(pt);

    while (1) {
        PT_YIELD_UNTIL(pt, getSn_RX_RSR(SOCK_STATE) > 0);

        // Read every waiting packet; only the newest is worth handing over.
        got = false;
        while (getSn_RX_RSR(SOCK_STATE) > 0) {
            int32_t len = recvfrom(SOCK_STATE, pkt, BUF_SIZE, from_ip, &from_port);
            if (len != STATE_PKT_LEN) {
                state_bad++;
                continue;
            }
            state_unpack(pkt, &m);
            uint16_t d = (uint16_t)(m.seq - last_seq);
            if (have_seq && d > 1 && d < 1000)   // >= 1000: Human Pico rebooted
                state_gaps += d - 1u;
            last_seq = m.seq;
            have_seq = true;
            state_pkts++;
            newest = m;
            got = true;
        }
        if (got)
            mbox_write(&g_state_mbox, &newest, sizeof(newest));
    }

    PT_END(pt);
}

static PT_THREAD(protothread_status_tx(struct pt *pt))
{
    static uint32_t seen = 0;
    static StatusMsg sm;
    static uint8_t pkt[STATUS_PKT_LEN];
    static uint8_t human_ip[4];

    PT_BEGIN(pt);
    net_ip(ID_HUMAN, human_ip);

    while (1) {
        PT_YIELD_UNTIL(pt, mbox_has_new(&g_status_mbox, seen));
        seen = mbox_read(&g_status_mbox, &sm, sizeof(sm));
        status_pack(&sm, pkt);
        if (sendto(SOCK_STATE, pkt, STATUS_PKT_LEN, human_ip, PORT_STATE) == STATUS_PKT_LEN)
            status_pkts++;
        else
            status_senderr++;
    }

    PT_END(pt);
}

// === core 1, AI: expert traffic (port 5002) =============================
// The one request in flight (game phase); written by expert_tx, read by expert_rx.
static uint32_t out_seq, out_t;
static int      out_k;
// Link test bookkeeping, per expert board.
static uint32_t lt_seq[3], lt_t[3];

#define LINKTEST_SEQ_BASE 0x80000000u

static PT_THREAD(protothread_expert_tx(struct pt *pt))
{
    static uint32_t seen = 0;
    static ReqSlot slot;
    static ExpertReq dummy;
    static int i, k;
    static int lt_fail[3];
    static uint8_t ip[4];

    PT_BEGIN(pt);

    // Boot link test: one full-size dummy request per frame to each expert board.
    // A board whose first 5 sends fail (missing: each send stalls ~40 ms on
    // ARP) is skipped for the rest of the test.
    memset(&dummy, 0, sizeof(dummy));
    for (i = 0; i < LINKTEST_PACKETS; i++) {
        for (k = 1; k <= 2; k++) {
            if (lt_fail[k] >= 5 && g_linktest.sent[k] == 0)
                continue;
            dummy.seq = LINKTEST_SEQ_BASE + (uint32_t)i;
            net_ip(EXPERT_BOARD(k), ip);
            lt_seq[k] = dummy.seq;
            lt_t[k] = time_us_32();
            if (sendto(SOCK_EXPERT, (uint8_t *)&dummy, sizeof(dummy), ip, PORT_EXPERT)
                    == (int32_t)sizeof(dummy))
                g_linktest.sent[k]++;
            else
                lt_fail[k]++;
            PT_YIELD(pt);   // let expert_rx catch the reply
        }
        PT_YIELD_usec(16667);
    }
    PT_YIELD_usec(50000);   // last replies
    g_linktest_done = true;

    while (1) {
        PT_YIELD_UNTIL(pt, mbox_has_new(&g_req_mbox, seen));
        seen = mbox_read(&g_req_mbox, &slot, sizeof(slot));
        k = slot.k;
        net_ip(EXPERT_BOARD(k), ip);
        out_k = k;
        out_seq = slot.req.seq;
        out_t = time_us_32();
        if (sendto(SOCK_EXPERT, (uint8_t *)&slot.req, sizeof(slot.req), ip, PORT_EXPERT)
                == (int32_t)sizeof(slot.req))
            g_link.sent[k]++;
        else
            g_link.senderr[k]++;
    }

    PT_END(pt);
}

static PT_THREAD(protothread_expert_rx(struct pt *pt))
{
    static uint8_t buf[256];
    static uint8_t from_ip[4];
    static uint16_t from_port;
    static RepSlot r;

    PT_BEGIN(pt);

    while (1) {
        PT_YIELD_UNTIL(pt, getSn_RX_RSR(SOCK_EXPERT) > 0);
        int32_t len = recvfrom(SOCK_EXPERT, buf, sizeof(buf), from_ip, &from_port);
        uint32_t now = time_us_32();
        int k = from_ip[3] == ID_E1 ? 1 : from_ip[3] == ID_E2 ? 2 : 0;
        if (len != (int32_t)sizeof(ExpertRep) || k == 0)
            continue;
        memcpy(&r.rep, buf, sizeof(r.rep));

        if (r.rep.seq >= LINKTEST_SEQ_BASE) {          // link-test reply
            if (r.rep.seq == lt_seq[k]) {
                uint32_t rtt = now - lt_t[k];
                g_linktest.got[k]++;
                g_linktest.rtt_sum[k] += rtt;
                if (rtt > g_linktest.rtt_max[k]) g_linktest.rtt_max[k] = rtt;
            } else {
                g_linktest.late[k]++;
            }
        } else if (k == out_k && r.rep.seq == out_seq) {
            uint32_t rtt = now - out_t;
            g_link.got[k]++;
            g_link.rtt_sum[k] += rtt;
            if (rtt > g_link.rtt_max[k]) g_link.rtt_max[k] = rtt;
            if (rtt > 16667) g_link.rtt_over_frame[k]++;
            r.k = (uint8_t)k;
            r.rtt_us = rtt;
            mbox_write(&g_rep_mbox, &r, sizeof(r));
        } else {
            g_link.late[k]++;
        }
    }

    PT_END(pt);
}
#endif

void core1_main()
{
    pt_add_thread(protothread_link_rx);
    pt_add_thread(protothread_link_tx);
#if defined(ROLE_HUMAN)
    pt_add_thread(protothread_state_tx);
    pt_add_thread(protothread_status_rx);
#else
    pt_add_thread(protothread_state_rx);
    pt_add_thread(protothread_status_tx);
    pt_add_thread(protothread_expert_tx);
    pt_add_thread(protothread_expert_rx);
#endif

    pt_schedule_start;
}

// === core 0: once a second, on-screen score + one STAT line over USB ====
static PT_THREAD(protothread_stats(struct pt *pt))
{
    static uint32_t sec = 0, last_state = 0, last_gaps = 0, last_status = 0;

    PT_BEGIN(pt);

    while (1) {
        snprintf(char_buffer_score, sizeof(char_buffer_score),
                 "Score: %d", (int)(received_score));
        led_update();

        sec++;
        uint32_t sp = state_pkts, sg = state_gaps, stp = status_pkts;
#if defined(ROLE_AI)
        ai_print_stats(sp - last_state, sg - last_gaps, state_bad);
        printf("STAT role=AI_GAME t=%lu dead_reckon=%lu status_sent_s=%lu status_senderr=%lu "
               "ball_sent=%lu ball_recv=%lu ball_bad=%lu ball_senderr=%lu ai_missed=%u human_missed=%u\n",
               (unsigned long)sec, (unsigned long)dead_reckon_frames,
               (unsigned long)(stp - last_status), (unsigned long)status_senderr,
               (unsigned long)msgs_sent, (unsigned long)msgs_recv, (unsigned long)msgs_bad,
               (unsigned long)send_errors, (unsigned)my_score, (unsigned)received_score);
        dead_reckon_frames = 0;
#else
        printf("STAT role=HUMAN t=%lu state_sent_s=%lu state_senderr=%lu status_recv_s=%lu status_bad=%lu "
               "ball_sent=%lu ball_recv=%lu ball_bad=%lu ball_senderr=%lu human_missed=%u ai_missed=%u\n",
               (unsigned long)sec, (unsigned long)(sp - last_state), (unsigned long)state_senderr,
               (unsigned long)(stp - last_status), (unsigned long)status_bad,
               (unsigned long)msgs_sent, (unsigned long)msgs_recv, (unsigned long)msgs_bad,
               (unsigned long)send_errors, (unsigned)my_score, (unsigned)received_score);
#endif
        last_state = sp;
        last_gaps = sg;
        last_status = stp;

        PT_YIELD_usec(1000000);
    }

    PT_END(pt);
}

int main()
{
    set_sys_clock_khz(150000, true);

    stdio_init_all();

#if defined(ROLE_HUMAN)
    // Initialize potentiometer ADC
    adc_init();
    adc_gpio_init(POT_PIN);
    adc_select_input(POT_MUX);
#endif

    // Initialize Ethernet
    gpio_init(LED_PIN);
    gpio_set_dir(LED_PIN, GPIO_OUT);
    gpio_put(LED_PIN, 1);

    sleep_ms(3000);
    printf("BOOT pong %s board .%d\n", BOARD_LETTER, MY_LAST_OCTET);

#if defined(ROLE_AI)
    // Golden test on this board's FPU before anything else (about 1 s)
    selftest_run();
    ai_init();
#endif

    net_init(MY_LAST_OCTET);
    net_ip(PEER_LAST_OCTET, g_peer_ip);

    bool ok = net_open_udp(SOCK_BALL, PORT_BALL) && net_open_udp(SOCK_STATE, PORT_STATE);
#if defined(ROLE_AI)
    ok = ok && net_open_udp(SOCK_EXPERT, PORT_EXPERT);
#endif
    if (!ok) {
        printf("ERROR socket() failed\n");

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
