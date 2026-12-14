/* Builds the MoE's inputs from the game state, the same way as
 * ml/pongml/split/env.py (Arena._feats / _push / obs / paddle_input).
 *
 * Coordinates are on the FULL 1280 x 480 field, AI paddle on the right.
 * Positions are Q.5 (ball top-left corner), velocities Q.11 px/frame.
 * Full-field x goes up to 1280 * 32 = 40960, which does not fit in a
 * 16-bit fix11_5, so x is passed as int32_t.
 *
 * Call once per frame, after the ball has moved:
 *   moe_input_push(&in, x, y, vx, vy, serve);   serve = 1 on the frame a new
 *                                               ball is served (and the first frame)
 *   moe_input_obs(&in, human_paddle_top_px, obs);
 *   paddle = moe_input_paddle(ai_paddle_top_px);
 */
#ifndef MOE_INPUT_H
#define MOE_INPUT_H

#include <stdint.h>
#include "moe_weights.h"

#define MOE_HISTORY ((MOE_IN - 1) / 4)

typedef struct {
    float hist[MOE_HISTORY][4];   /* [0] = newest frame: x, y, vx, vy */
    int   started;
} MoeInput;

void  moe_input_reset(MoeInput *in);
void  moe_input_push(MoeInput *in, int32_t x_q5, int32_t y_q5,
                     int32_t vx_q11, int32_t vy_q11, int serve);
void  moe_input_obs(const MoeInput *in, int human_paddle_top_px, float obs[MOE_IN]);
float moe_input_paddle(int ai_paddle_top_px);

#endif
