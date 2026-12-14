/* ai.c -- MoE driver on the AI Pico (core 0 only, except the mailboxes).
 *
 * Every frame:
 *   1. Push the ball state into the 4-frame history, build obs and paddle.
 *   2. If last frame sent a request to a remote expert, finish it now:
 *      reply with the right seq -> use it (and check it against a local
 *      computation: VERIFY); no reply -> compute that expert locally
 *      (fallback). Either way, head -> move.
 *   3. Trunk + router for this frame. Expert 0, or a remote expert that is
 *      marked down / not yet link-tested: run it locally now, head -> move.
 *      Otherwise: send the request and leave the move to step 2 next frame.
 * The paddle always uses the newest move that exists.
 */
#include "ai.h"

#include <stdio.h>
#include <string.h>

#include "pico/stdlib.h"

#include "moe.h"
#include "moe_input.h"
#include "policy.h"

_Static_assert(EXPERT_H == MOE_H, "protocol EXPERT_H must match the model's MOE_H");

Mailbox g_req_mbox;
Mailbox g_rep_mbox;
LinkTest g_linktest;
volatile bool g_linktest_done = false;
LinkStats g_link;

#define MOVE_STAY 2

static MoeInput s_in;
static int      s_cur  = -1;          /* expert in charge; -1 only before the first frame */
static int      s_move = MOVE_STAY;

static struct {
    bool     active;
    uint32_t seq;
    int      k;
    float    h[MOE_H];
    float    paddle;
} s_pend;

static uint32_t s_req_seq = 0;
static uint32_t s_rep_seen = 0;
static int      s_miss_streak[MOE_N_EXP];
static uint64_t s_down_until[MOE_N_EXP];

/* statistics (core 0 only) */
static struct {
    uint32_t frames;
    uint32_t usage[MOE_N_EXP];
    uint32_t remote_ok, fallback, down_frames, down_events, verify_bad;
    uint32_t us_trunk_sum, us_trunk_max, us_route_sum, us_route_max;
    uint32_t us_exp_sum, us_exp_max, us_exp_n, us_head_sum, us_head_max, us_head_n;
} s_win;                          /* reset every second */

static struct {
    uint32_t ai_hit[MOE_N_EXP], ai_miss[MOE_N_EXP];
    uint32_t usage[MOE_N_EXP];
    uint32_t remote_ok, fallback, down_events, verify_bad, frames;
} s_tot;                          /* since boot */

static inline void upd(uint32_t *sum, uint32_t *mx, uint32_t v)
{
    *sum += v;
    if (v > *mx) *mx = v;
}

void ai_init(void)
{
    moe_input_reset(&s_in);
    s_cur = -1;
    s_move = MOVE_STAY;
    s_pend.active = false;
}

static void finish_pending(void)
{
    float out[MOE_H];
    bool got = false;

    if (mbox_has_new(&g_rep_mbox, s_rep_seen)) {
        RepSlot r;
        s_rep_seen = mbox_read(&g_rep_mbox, &r, sizeof(r));
        if (r.k == s_pend.k && r.rep.seq == s_pend.seq) {
            memcpy(out, r.rep.out, sizeof(out));
            got = true;
        }
    }

    int k = s_pend.k;
    if (got) {
        /* VERIFY: the remote board runs the same code on the same floats,
         * so its answer must be bit-identical to ours. */
        float mine[MOE_H];
        moe_expert(k, s_pend.h, s_pend.paddle, mine);
        if (memcmp(mine, out, sizeof(out)) != 0) {
            s_win.verify_bad++;
            s_tot.verify_bad++;
        }
        s_miss_streak[k] = 0;
        s_win.remote_ok++;
        s_tot.remote_ok++;
    } else {
        moe_expert(k, s_pend.h, s_pend.paddle, out);   /* fallback: all weights are in flash */
        s_win.fallback++;
        s_tot.fallback++;
        if (++s_miss_streak[k] >= EXPERT_DOWN_AFTER) {
            s_down_until[k] = time_us_64() + (uint64_t)EXPERT_DOWN_MS * 1000u;
            s_miss_streak[k] = 0;
            s_win.down_events++;
            s_tot.down_events++;
        }
    }
    s_move = moe_head(s_pend.h, out, s_pend.paddle, NULL);
    s_pend.active = false;
}

void ai_step(const AiIn *in, AiOut *o)
{
    float obs[MOE_IN], h[MOE_H], aux[2], out[MOE_H];
    bool fallback = false;

    moe_input_push(&s_in, in->x_q5, in->y_q5, in->vx_q11, in->vy_q11, in->serve);
    moe_input_obs(&s_in, in->human_top_px, obs);
    float paddle = moe_input_paddle(in->ai_top_px);

    /* 1. last frame's remote expert */
    if (s_pend.active) {
        uint32_t fb_before = s_win.fallback;
        finish_pending();
        fallback = s_win.fallback != fb_before;
    }

    /* 2. this frame: trunk + router */
    uint32_t t0 = time_us_32();
    moe_trunk(obs, h, aux);
    uint32_t t1 = time_us_32();
    s_cur = moe_route(aux, obs, s_cur, NULL);
    uint32_t t2 = time_us_32();
    upd(&s_win.us_trunk_sum, &s_win.us_trunk_max, t1 - t0);
    upd(&s_win.us_route_sum, &s_win.us_route_max, t2 - t1);

    int k = s_cur;
    bool down = k != 0 && time_us_64() < s_down_until[k];
    bool remote = k != 0 && g_linktest_done && !down;

    if (!remote) {
        uint32_t t3 = time_us_32();
        moe_expert(k, h, paddle, out);
        uint32_t t4 = time_us_32();
        s_move = moe_head(h, out, paddle, NULL);
        uint32_t t5 = time_us_32();
        upd(&s_win.us_exp_sum, &s_win.us_exp_max, t4 - t3);
        s_win.us_exp_n++;
        upd(&s_win.us_head_sum, &s_win.us_head_max, t5 - t4);
        s_win.us_head_n++;
        if (k != 0) {               /* a remote expert we ran here instead */
            fallback = true;
            s_win.down_frames++;
        }
    } else {
        static ReqSlot slot;
        slot.k = (uint8_t)k;
        slot.req.seq = ++s_req_seq;
        memcpy(slot.req.h, h, sizeof(h));
        slot.req.paddle = paddle;
        mbox_write(&g_req_mbox, &slot, sizeof(slot));

        s_pend.active = true;
        s_pend.seq = slot.req.seq;
        s_pend.k = k;
        memcpy(s_pend.h, h, sizeof(h));
        s_pend.paddle = paddle;
        /* s_move keeps the newest move we have (from step 1 or earlier) */
    }

    s_win.frames++;
    s_win.usage[k]++;
    s_tot.frames++;
    s_tot.usage[k]++;

    o->move = s_move;
    o->cur = k;
    o->fallback = fallback;
}

void ai_note_ai_hit(int cur)   { if (cur >= 0 && cur < MOE_N_EXP) s_tot.ai_hit[cur]++; }
void ai_note_ai_miss(int cur)  { if (cur >= 0 && cur < MOE_N_EXP) s_tot.ai_miss[cur]++; }

static uint32_t avg(uint32_t sum, uint32_t n) { return n ? sum / n : 0; }

void ai_print_stats(uint32_t state_pps, uint32_t state_gaps, uint32_t state_bad)
{
    static uint32_t sec = 0;
    static uint32_t last_sent[3], last_got[3], last_rtt_sum[3];
    sec++;

    uint32_t f = s_win.frames;
    printf("STAT role=AI t=%lu fps=%lu cur=%d state_pps=%lu state_gaps=%lu state_bad=%lu "
           "share=%lu/%lu/%lu remote_ok=%lu fallback=%lu down_frames=%lu down_events=%lu verify_bad=%lu "
           "us_trunk=%lu/%lu us_route=%lu/%lu us_exp=%lu/%lu us_head=%lu/%lu",
           (unsigned long)sec, (unsigned long)f, s_cur,
           (unsigned long)state_pps, (unsigned long)state_gaps, (unsigned long)state_bad,
           (unsigned long)s_win.usage[0], (unsigned long)s_win.usage[1], (unsigned long)s_win.usage[2],
           (unsigned long)s_win.remote_ok, (unsigned long)s_win.fallback,
           (unsigned long)s_win.down_frames, (unsigned long)s_win.down_events,
           (unsigned long)s_win.verify_bad,
           (unsigned long)avg(s_win.us_trunk_sum, f), (unsigned long)s_win.us_trunk_max,
           (unsigned long)avg(s_win.us_route_sum, f), (unsigned long)s_win.us_route_max,
           (unsigned long)avg(s_win.us_exp_sum, s_win.us_exp_n), (unsigned long)s_win.us_exp_max,
           (unsigned long)avg(s_win.us_head_sum, s_win.us_head_n), (unsigned long)s_win.us_head_max);
    for (int k = 1; k <= 2; k++) {
        uint32_t sent = g_link.sent[k], got = g_link.got[k], rs = g_link.rtt_sum[k];
        uint32_t dg = got - last_got[k];
        printf(" e%d_sent=%lu e%d_got=%lu e%d_rtt_avg=%lu e%d_rtt_max=%lu e%d_late=%lu e%d_over_frame=%lu e%d_senderr=%lu",
               k, (unsigned long)(sent - last_sent[k]), k, (unsigned long)dg,
               k, (unsigned long)(dg ? (rs - last_rtt_sum[k]) / dg : 0),
               k, (unsigned long)g_link.rtt_max[k], k, (unsigned long)g_link.late[k],
               k, (unsigned long)g_link.rtt_over_frame[k], k, (unsigned long)g_link.senderr[k]);
        last_sent[k] = sent;
        last_got[k] = got;
        last_rtt_sum[k] = rs;
    }
    printf("\n");
    memset(&s_win, 0, sizeof(s_win));

    if (sec % 5 == 1) {
        printf("INFO golden done=%d frames=%d recorded_inputs: expert_mismatch=%d move_mismatch=%d "
               "c_inputs: expert_mismatch=%d move_mismatch=%d moe_step_us_avg=%lu moe_step_us_max=%lu\n",
               g_golden.done, g_golden.frames, g_golden.bad_expert[0], g_golden.bad_move[0],
               g_golden.bad_expert[1], g_golden.bad_move[1],
               (unsigned long)g_golden.us_avg, (unsigned long)g_golden.us_max);
        printf("INFO linktest done=%d", (int)g_linktest_done);
        for (int k = 1; k <= 2; k++) {
            uint32_t g = g_linktest.got[k];
            printf(" e%d_sent=%lu e%d_got=%lu e%d_late=%lu e%d_rtt_avg=%lu e%d_rtt_max=%lu",
                   k, (unsigned long)g_linktest.sent[k], k, (unsigned long)g,
                   k, (unsigned long)g_linktest.late[k],
                   k, (unsigned long)(g ? g_linktest.rtt_sum[k] / g : 0),
                   k, (unsigned long)g_linktest.rtt_max[k]);
        }
        printf("\n");
        printf("INFO totals frames=%lu share=%lu/%lu/%lu remote_ok=%lu fallback=%lu down_events=%lu "
               "verify_bad=%lu",
               (unsigned long)s_tot.frames, (unsigned long)s_tot.usage[0],
               (unsigned long)s_tot.usage[1], (unsigned long)s_tot.usage[2],
               (unsigned long)s_tot.remote_ok, (unsigned long)s_tot.fallback,
               (unsigned long)s_tot.down_events, (unsigned long)s_tot.verify_bad);
        for (int k = 0; k < MOE_N_EXP; k++)
            printf(" e%d_ai_hit=%lu e%d_ai_miss=%lu", k, (unsigned long)s_tot.ai_hit[k],
                   k, (unsigned long)s_tot.ai_miss[k]);
        printf("\n");
    }
}
