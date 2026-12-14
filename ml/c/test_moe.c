/* Laptop-only check: run moe.c and moe_input.c on recorded games and
 * compare with PyTorch / env.py.
 *   gcc -O2 -std=c99 -o test_moe test_moe.c moe.c moe_input.c -lm && ./test_moe
 * Part 1 feeds the recorded model inputs straight to moe.c.
 * Part 2 builds the inputs from the raw game state with moe_input.c (the
 * way the AI board will) and runs the whole chain.
 * Exit code 0 = every frame picks the same expert and move as PyTorch. */
#include <math.h>
#include <stdio.h>
#include "moe.h"
#include "moe_input.h"
#include "moe_golden.h"

static int run(int build_inputs)
{
    int bad_expert = 0, bad_move = 0, n = 0;
    float max_dp = 0.0f, max_ds = 0.0f, max_dobs = 0.0f;
    for (int g = 0; g < GOLD_GAMES; g++) {
        int cur = -1;
        MoeInput in;
        moe_input_reset(&in);
        moe_input_push(&in, gold_init[g][0], gold_init[g][1], gold_init[g][2], gold_init[g][3], 1);
        for (int t = 0; t < GOLD_FRAMES; t++, n++) {
            const int32_t *s = gold_state[g][t];
            float obs[MOE_IN], paddle, probs[MOE_N_EXP], scores[MOE_N_MOVES];
            if (build_inputs) {
                moe_input_push(&in, s[0], s[1], s[2], s[3], s[6]);
                moe_input_obs(&in, s[4], obs);
                paddle = moe_input_paddle(s[5]);
                for (int k = 0; k < MOE_IN; k++)
                    max_dobs = fmaxf(max_dobs, fabsf(obs[k] - gold_obs[g][t][k]));
                max_dobs = fmaxf(max_dobs, fabsf(paddle - gold_pad[g][t]));
            } else {
                for (int k = 0; k < MOE_IN; k++)
                    obs[k] = gold_obs[g][t][k];
                paddle = gold_pad[g][t];
            }
            int move = moe_step(obs, paddle, &cur, probs, scores);
            for (int k = 0; k < MOE_N_EXP; k++)
                max_dp = fmaxf(max_dp, fabsf(probs[k] - gold_probs[g][t][k]));
            for (int k = 0; k < MOE_N_MOVES; k++)
                max_ds = fmaxf(max_ds, fabsf(scores[k] - gold_scores[g][t][k]));
            if (cur != gold_expert[g][t]) {
                if (bad_expert++ < 5)
                    printf("game %d frame %d: expert C=%d torch=%d\n", g, t, cur, gold_expert[g][t]);
                cur = gold_expert[g][t]; /* keep following torch so one flip doesn't cascade */
            }
            if (move != gold_move[g][t] && bad_move++ < 5)
                printf("game %d frame %d: move C=%d torch=%d\n", g, t, move, gold_move[g][t]);
        }
    }
    printf("%s: frames %d, expert mismatches %d, move mismatches %d, "
           "max |dobs| %.3g, max |dprob| %.3g, max |dscore| %.3g\n",
           build_inputs ? "inputs built in C" : "recorded inputs ",
           n, bad_expert, bad_move, max_dobs, max_dp, max_ds);
    return bad_expert || bad_move;
}

int main(void)
{
    int bad = run(0);
    bad |= run(1);
    return bad ? 1 : 0;
}
