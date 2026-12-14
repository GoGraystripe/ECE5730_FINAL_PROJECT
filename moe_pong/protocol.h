/* protocol.h -- everything that goes over the wire between the four Picos.
 *
 * PROPOSED (see DECISIONS.md): Ludvig reviews and owns this file.
 *
 * Network: one flat subnet 192.168.11.0/24 on an unmanaged switch, static IPs.
 * A board's ID is the last byte of its IP and of its MAC.
 *
 *   ID  board       screen      runs
 *    2  Human Pico  left VGA    game + pot paddle
 *    3  AI Pico     right VGA   game + MoE trunk/router/head + expert E0
 *    4  Expert-1    none        expert E1 (1 wall bounce left)
 *    5  Expert-2    none        expert E2 (2-3 wall bounces left)
 *
 * One UDP port (and one W5100S hardware socket) per kind of traffic, so a
 * receive thread knows what it is reading from the socket alone. No type
 * byte; every receiver checks the exact length and drops anything else.
 *
 * Byte order:
 *   - Game packets (ball, state, status) are big-endian, packed by hand,
 *     the same as Spencer's original 7-byte ball packet.
 *   - Expert packets are packed C structs copied as-is: little-endian u32
 *     and raw IEEE-754 floats. Both ends are RP2350s, so the floats arrive
 *     bit-exact with no conversion (33 byte swaps per packet saved).
 */
#ifndef PROTOCOL_H
#define PROTOCOL_H

#include <stdint.h>
#include <string.h>

/* ---- boards --------------------------------------------------------- */
#define ID_HUMAN  2
#define ID_AI     3
#define ID_E1     4
#define ID_E2     5

#define NET_IP0 192
#define NET_IP1 168
#define NET_IP2 11

/* Board that runs remote expert k (k = 1 or 2). E0 always runs on the AI Pico. */
#define EXPERT_BOARD(k)  ((k) == 1 ? ID_E1 : ID_E2)

/* ---- ports and W5100S sockets (4 hardware sockets in total) ---------- */
#define PORT_BALL    5000   /* ball handover, Human <-> AI            */
#define PORT_STATE   5001   /* state Human -> AI, status AI -> Human  */
#define PORT_EXPERT  5002   /* expert request/reply, AI <-> experts   */

#define SOCK_BALL    0
#define SOCK_STATE   1
#define SOCK_EXPERT  2

/* ---- ball handover, port 5000, both directions: 7 bytes ---------------
 *   [0..1] y   fix11_5 (Q.5 px), ball top-left
 *   [2..3] vx  fix5_11 (Q.11 px/frame)
 *   [4..5] vy  fix5_11
 *   [6]    sender's score
 * x is not sent: the receiver puts the ball at its own shared wall.
 * Unchanged from Spencer's pong_ethernet.c. */
#define BALL_PKT_LEN 7

/* ---- state, port 5001, Human -> AI, every frame: 13 bytes --------------
 *   [0..1]  seq       u16, +1 per frame (gaps = lost packets)
 *   [2]     flags     bit0 ball is on the human screen, bit1 served this frame
 *   [3..4]  x         i16 Q.5, ball top-left on the human screen (0..640 px,
 *                     so <= 20480: fits in 16 bits)
 *   [5..6]  y         i16 Q.5
 *   [7..8]  vx        i16 Q.11
 *   [9..10] vy        i16 Q.11
 *   [11..12] paddle_y u16 px, human paddle top
 */
#define STATE_PKT_LEN   13
#define STATE_F_ON_SCREEN 0x01
#define STATE_F_SERVE     0x02

typedef struct {
    uint16_t seq;
    uint8_t  flags;
    int16_t  x, y, vx, vy;
    uint16_t paddle_y;
} StateMsg;

/* ---- status, port 5001, AI -> Human, every frame: 4 bytes --------------
 *   [0..1] seq    u16
 *   [2]    cur    expert in charge (0, 1, 2), colours the ball on the human screen
 *   [3]    flags  bit0 this frame's expert came from the local fallback
 */
#define STATUS_PKT_LEN    4
#define STATUS_F_FALLBACK 0x01

typedef struct {
    uint16_t seq;
    uint8_t  cur;
    uint8_t  flags;
} StatusMsg;

/* ---- expert request / reply, port 5002 --------------------------------
 * The AI Pico runs the trunk and router, then sends h (32 floats) and the
 * AI paddle input to the board that holds the chosen expert. The reply is
 * the expert's 32 outputs. seq is echoed so a late reply is recognised. */
#define EXPERT_H 32   /* must equal MOE_H (checked in ai.c / expert_main.c) */

typedef struct __attribute__((packed)) {
    uint32_t seq;
    float    h[EXPERT_H];
    float    paddle;
} ExpertReq;          /* 4 + 128 + 4 = 136 bytes */

typedef struct __attribute__((packed)) {
    uint32_t seq;
    float    out[EXPERT_H];
} ExpertRep;          /* 4 + 128 = 132 bytes */

_Static_assert(sizeof(ExpertReq) == 136, "ExpertReq must be 136 bytes");
_Static_assert(sizeof(ExpertRep) == 132, "ExpertRep must be 132 bytes");

/* ---- big-endian packing helpers ---------------------------------------- */
static inline void put_u16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)(v >> 8); p[1] = (uint8_t)v; }
static inline uint16_t get_u16(const uint8_t *p)    { return (uint16_t)(((uint16_t)p[0] << 8) | p[1]); }

static inline void state_pack(const StateMsg *s, uint8_t pkt[STATE_PKT_LEN])
{
    put_u16(pkt + 0, s->seq);
    pkt[2] = s->flags;
    put_u16(pkt + 3, (uint16_t)s->x);
    put_u16(pkt + 5, (uint16_t)s->y);
    put_u16(pkt + 7, (uint16_t)s->vx);
    put_u16(pkt + 9, (uint16_t)s->vy);
    put_u16(pkt + 11, s->paddle_y);
}

static inline void state_unpack(const uint8_t pkt[STATE_PKT_LEN], StateMsg *s)
{
    s->seq      = get_u16(pkt + 0);
    s->flags    = pkt[2];
    s->x        = (int16_t)get_u16(pkt + 3);   /* cast back to signed: -4096 stays negative */
    s->y        = (int16_t)get_u16(pkt + 5);
    s->vx       = (int16_t)get_u16(pkt + 7);
    s->vy       = (int16_t)get_u16(pkt + 9);
    s->paddle_y = get_u16(pkt + 11);
}

static inline void status_pack(const StatusMsg *s, uint8_t pkt[STATUS_PKT_LEN])
{
    put_u16(pkt + 0, s->seq);
    pkt[2] = s->cur;
    pkt[3] = s->flags;
}

static inline void status_unpack(const uint8_t pkt[STATUS_PKT_LEN], StatusMsg *s)
{
    s->seq   = get_u16(pkt + 0);
    s->cur   = pkt[2];
    s->flags = pkt[3];
}

#endif
