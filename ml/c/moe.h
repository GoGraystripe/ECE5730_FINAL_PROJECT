/* MoE AI paddle inference (float32), matching ml/pongml/split/model.py.
 *
 * Split across Picos the same way as in training:
 *   Pico A:       moe_trunk -> moe_route -> (send h + paddle to expert) -> moe_head
 *   expert Pico:  moe_expert
 * moe_step runs everything on one board (for the laptop test, or a 1-Pico fallback).
 *
 * Inputs (all floats, built from the game state every frame):
 *   obs[0..15]  4 frames of ball state, newest first; each frame is
 *               x_px/1280, y_px/480, vx/MOE_MAX_SPEED_Q11, vy/MOE_MAX_SPEED_Q11
 *               (ball top-left corner; velocities in Q.11, so /12 px for a 12 px cap)
 *               On a new serve all 4 frames are filled with the serve state.
 *   obs[16]     human paddle center / 480
 *   paddle      AI paddle center / 480 (never goes into the trunk)
 * Output: move 0..4 = up 6 px, up 1.5 px, stay, down 1.5 px, down 6 px
 *         (per frame), applied on the NEXT frame.
 */
#ifndef MOE_API_H
#define MOE_API_H

#include "moe_weights.h"

void moe_trunk(const float obs[MOE_IN], float h[MOE_H], float aux[2]);

/* cur = expert in charge last frame, or -1 on the first frame.
 * Returns the expert in charge now (top-1 with hysteresis). probs may be NULL. */
int moe_route(const float aux[2], const float obs[MOE_IN], int cur, float probs[MOE_N_EXP]);

void moe_expert(int k, const float h[MOE_H], float paddle, float out[MOE_H]);

/* Returns the move (argmax of scores). scores may be NULL. */
int moe_head(const float h[MOE_H], const float e_out[MOE_H], float paddle,
             float scores[MOE_N_MOVES]);

int moe_step(const float obs[MOE_IN], float paddle, int *cur,
             float probs[MOE_N_EXP], float scores[MOE_N_MOVES]);

#endif
