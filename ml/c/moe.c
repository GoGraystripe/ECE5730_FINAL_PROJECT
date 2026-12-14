#include <math.h>
#include <stddef.h>
#include "moe.h"

/* y = W x + b, W is [n_out][n_in] row-major (torch nn.Linear layout) */
static void linear(const float *w, const float *b, const float *x, float *y,
                   int n_in, int n_out, int relu)
{
    for (int o = 0; o < n_out; o++) {
        float s = b[o];
        for (int i = 0; i < n_in; i++)
            s += w[o * n_in + i] * x[i];
        y[o] = (relu && s < 0.0f) ? 0.0f : s;
    }
}

static int argmax(const float *v, int n)
{
    int best = 0;
    for (int i = 1; i < n; i++)
        if (v[i] > v[best])
            best = i;
    return best;
}

void moe_trunk(const float obs[MOE_IN], float h[MOE_H], float aux[2])
{
    float t1[MOE_T1];
    linear(&moe_t1_w[0][0], moe_t1_b, obs, t1, MOE_IN, MOE_T1, 1);
    linear(&moe_t2_w[0][0], moe_t2_b, t1, h, MOE_T1, MOE_H, 1);
    linear(&moe_aux_w[0][0], moe_aux_b, h, aux, MOE_H, 2, 0);
}

int moe_route(const float aux[2], const float obs[MOE_IN], int cur, float probs[MOE_N_EXP])
{
    float feat[MOE_R_IN], hid[MOE_R_HID], logit[MOE_N_EXP], p[MOE_N_EXP];
    feat[0] = fabsf(aux[0]);               /* |y_u - center| / H: bounce count */
    feat[1] = obs[2] > 0.0f ? 1.0f : 0.0f; /* ball moving toward the AI */
    linear(&moe_r1_w[0][0], moe_r1_b, feat, hid, MOE_R_IN, MOE_R_HID, 1);
    linear(&moe_r2_w[0][0], moe_r2_b, hid, logit, MOE_R_HID, MOE_N_EXP, 0);

    float mx = logit[argmax(logit, MOE_N_EXP)], sum = 0.0f;
    for (int k = 0; k < MOE_N_EXP; k++) {
        p[k] = expf(logit[k] - mx);
        sum += p[k];
    }
    for (int k = 0; k < MOE_N_EXP; k++) {
        p[k] /= sum;
        if (probs != NULL)
            probs[k] = p[k];
    }

    int best = argmax(p, MOE_N_EXP);
    if (cur < 0 || p[best] - p[cur] > MOE_HYSTERESIS)
        return best;
    return cur;
}

void moe_expert(int k, const float h[MOE_H], float paddle, float out[MOE_H])
{
    float in[MOE_H + 1], hid[MOE_E_HID];
    for (int i = 0; i < MOE_H; i++)
        in[i] = h[i];
    in[MOE_H] = paddle;
    linear(&moe_e1_w[k][0][0], moe_e1_b[k], in, hid, MOE_H + 1, MOE_E_HID, 1);
    linear(&moe_e2_w[k][0][0], moe_e2_b[k], hid, out, MOE_E_HID, MOE_H, 0);
}

int moe_head(const float h[MOE_H], const float e_out[MOE_H], float paddle,
             float scores[MOE_N_MOVES])
{
    float in[MOE_H + 1], s[MOE_N_MOVES];
    for (int i = 0; i < MOE_H; i++)
        in[i] = h[i] + e_out[i];
    in[MOE_H] = paddle;
    linear(&moe_head_w[0][0], moe_head_b, in, s, MOE_H + 1, MOE_N_MOVES, 0);
    if (scores != NULL)
        for (int i = 0; i < MOE_N_MOVES; i++)
            scores[i] = s[i];
    return argmax(s, MOE_N_MOVES);
}

int moe_step(const float obs[MOE_IN], float paddle, int *cur,
             float probs[MOE_N_EXP], float scores[MOE_N_MOVES])
{
    float h[MOE_H], aux[2], e_out[MOE_H];
    moe_trunk(obs, h, aux);
    *cur = moe_route(aux, obs, *cur, probs);
    moe_expert(*cur, h, paddle, e_out);
    return moe_head(h, e_out, paddle, scores);
}
