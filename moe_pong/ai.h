/* ai.h -- the MoE AI paddle on the AI Pico.
 *
 * Core 0 calls ai_step() once per frame. Remote experts go through two
 * mailboxes that core 1 (pong.c) turns into UDP packets on port 5002:
 *   g_req_mbox  core 0 -> core 1   {k, ExpertReq}
 *   g_rep_mbox  core 1 -> core 0   {k, rtt, ExpertRep}
 */
#ifndef AI_H
#define AI_H

#include <stdbool.h>
#include <stdint.h>

#include "netlink.h"
#include "protocol.h"

typedef struct {
    uint8_t   k;          /* expert index, 1 or 2 */
    ExpertReq req;
} ReqSlot;

typedef struct {
    uint8_t   k;
    uint32_t  rtt_us;
    ExpertRep rep;
} RepSlot;

_Static_assert(sizeof(ReqSlot) <= MBOX_MAX, "ReqSlot too big for a mailbox");
_Static_assert(sizeof(RepSlot) <= MBOX_MAX, "RepSlot too big for a mailbox");

extern Mailbox g_req_mbox;
extern Mailbox g_rep_mbox;

/* Link test (core 1 runs it at boot, then sets g_linktest_done). Index = expert 1, 2. */
typedef struct {
    volatile uint32_t sent[3], got[3], late[3];
    volatile uint32_t rtt_sum[3], rtt_max[3];
} LinkTest;
extern LinkTest          g_linktest;
extern volatile bool     g_linktest_done;

/* Running link statistics for the game phase, written by core 1. */
typedef struct {
    volatile uint32_t sent[3], got[3], late[3], senderr[3];
    volatile uint32_t rtt_sum[3], rtt_max[3], rtt_over_frame[3];
} LinkStats;
extern LinkStats g_link;

/* Golden self-test result (selftest.c). */
typedef struct {
    int done;
    int frames;
    int bad_expert[2], bad_move[2];   /* [0] recorded inputs, [1] inputs built in C */
    uint32_t us_avg, us_max;          /* moe_step, whole model on one board */
} GoldenResult;
extern GoldenResult g_golden;
void selftest_run(void);              /* core 0, at boot, before VGA */

/* One frame of the game as the model sees it (full 1280 x 480 field). */
typedef struct {
    int32_t x_q5, y_q5;      /* ball top-left, Q.5 px, full field */
    int32_t vx_q11, vy_q11;  /* Q.11 px/frame */
    int     serve;           /* 1 on the frame a new ball was served */
    int     human_top_px;    /* human paddle top */
    int     ai_top_px;       /* AI paddle top (after this frame's move) */
} AiIn;

typedef struct {
    int  move;       /* 0..4, apply at the start of the next frame */
    int  cur;        /* expert in charge this frame */
    bool fallback;   /* this frame used a locally computed remote expert */
} AiOut;

void ai_init(void);
void ai_step(const AiIn *in, AiOut *out);

/* Game events, for the AI miss rate per expert (expert in charge at the time). */
void ai_note_ai_hit(int cur);
void ai_note_ai_miss(int cur);

/* Core 0, once a second: one STAT line; every 5 s also the INFO lines. */
void ai_print_stats(uint32_t state_pps, uint32_t state_gaps, uint32_t state_bad);

#endif
