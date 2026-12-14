/* selftest.c -- golden test, run on the AI Pico at boot (about 1 s).
 *
 * Same check as ml/c/test_moe.c, on the Pico's own FPU: 4 recorded games x
 * 900 frames from PyTorch. Pass 0 feeds the recorded model inputs straight
 * to moe.c; pass 1 builds the inputs from the raw game state with
 * moe_input.c, the way the game does. Results are printed in the INFO
 * golden line every 5 s, so they're visible whenever the monitor attaches.
 */
#include <math.h>
#include <stdint.h>

#include "pico/stdlib.h"

#include "ai.h"
#include "moe.h"
#include "moe_input.h"
#include "moe_golden.h"

GoldenResult g_golden;

static void run_pass(int build_inputs)
{
    int bad_expert = 0, bad_move = 0;
    uint64_t us_sum = 0;
    uint32_t us_max = 0;

    for (int g = 0; g < GOLD_GAMES; g++) {
        int cur = -1;
        MoeInput in;
        moe_input_reset(&in);
        moe_input_push(&in, gold_init[g][0], gold_init[g][1], gold_init[g][2], gold_init[g][3], 1);
        for (int t = 0; t < GOLD_FRAMES; t++) {
            const int32_t *s = gold_state[g][t];
            float obs[MOE_IN], paddle;
            if (build_inputs) {
                moe_input_push(&in, s[0], s[1], s[2], s[3], s[6]);
                moe_input_obs(&in, s[4], obs);
                paddle = moe_input_paddle(s[5]);
            } else {
                for (int k = 0; k < MOE_IN; k++)
                    obs[k] = gold_obs[g][t][k];
                paddle = gold_pad[g][t];
            }
            uint32_t t0 = time_us_32();
            int move = moe_step(obs, paddle, &cur, NULL, NULL);
            uint32_t dt = time_us_32() - t0;
            us_sum += dt;
            if (dt > us_max) us_max = dt;

            if (cur != gold_expert[g][t]) {
                bad_expert++;
                cur = gold_expert[g][t];   /* follow torch so one flip doesn't cascade */
            }
            if (move != gold_move[g][t])
                bad_move++;
        }
    }
    g_golden.bad_expert[build_inputs] = bad_expert;
    g_golden.bad_move[build_inputs] = bad_move;
    if (!build_inputs) {
        g_golden.us_avg = (uint32_t)(us_sum / (GOLD_GAMES * GOLD_FRAMES));
        g_golden.us_max = us_max;
    }
}

void selftest_run(void)
{
    run_pass(0);
    run_pass(1);
    g_golden.frames = GOLD_GAMES * GOLD_FRAMES;
    g_golden.done = 1;
}
