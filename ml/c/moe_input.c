#include "moe_input.h"

void moe_input_reset(MoeInput *in)
{
    in->started = 0;
}

void moe_input_push(MoeInput *in, int32_t x_q5, int32_t y_q5,
                    int32_t vx_q11, int32_t vy_q11, int serve)
{
    float f[4];
    f[0] = (float)x_q5 / (float)(MOE_FIELD_W << 5);
    f[1] = (float)y_q5 / (float)(MOE_FIELD_H << 5);
    f[2] = (float)vx_q11 / (float)MOE_MAX_SPEED_Q11;
    f[3] = (float)vy_q11 / (float)MOE_MAX_SPEED_Q11;

    if (serve || !in->started) {
        /* new ball: every history slot holds the serve state */
        for (int t = 0; t < MOE_HISTORY; t++)
            for (int k = 0; k < 4; k++)
                in->hist[t][k] = f[k];
        in->started = 1;
        return;
    }
    for (int t = MOE_HISTORY - 1; t > 0; t--)     /* shift older */
        for (int k = 0; k < 4; k++)
            in->hist[t][k] = in->hist[t - 1][k];
    for (int k = 0; k < 4; k++)
        in->hist[0][k] = f[k];
}

void moe_input_obs(const MoeInput *in, int human_paddle_top_px, float obs[MOE_IN])
{
    for (int t = 0; t < MOE_HISTORY; t++)
        for (int k = 0; k < 4; k++)
            obs[4 * t + k] = in->hist[t][k];
    obs[MOE_IN - 1] = (float)(human_paddle_top_px + MOE_PADDLE_H / 2) / (float)MOE_FIELD_H;
}

float moe_input_paddle(int ai_paddle_top_px)
{
    return (float)(ai_paddle_top_px + MOE_PADDLE_H / 2) / (float)MOE_FIELD_H;
}
