/* policy.h -- timing and fallback numbers.
 *
 * PROPOSED (see DECISIONS.md): Ludvig reviews and owns these values.
 *
 * Remote experts are pipelined across frames (Ludvig's choice):
 *   frame t     AI Pico runs trunk + router; if a remote expert is in charge,
 *               it sends {seq, h, paddle} and keeps h, paddle for later.
 *   frame t+1   before anything else, it looks for the reply with that seq.
 *               Found: head(h, reply) -> move. Not found: it computes the same
 *               expert locally (it has all weights in flash) -> move, and
 *               counts a fallback.
 * So the deadline is one frame (16.7 ms at 60 Hz) and a remote expert's move
 * reaches the paddle one frame later than in training. E0 runs locally and
 * is not delayed.
 */
#ifndef POLICY_H
#define POLICY_H

/* After this many fallbacks in a row for one expert, stop asking its board ... */
#define EXPERT_DOWN_AFTER   3
/* ... for this long, and run that expert locally without waiting. Then retry. */
#define EXPERT_DOWN_MS      1000

/* W5100S retransmission for ARP (who has this IP?). sendto() busy-waits until
 * the packet is out, so a missing board stalls core 1 for about
 * RTR x 100 us x (RCR + 1). Datasheet defaults are 200 ms x 9 = 1.8 s;
 * these give 20 ms x 2 = 40 ms. Core 0 (game, drawing, MoE) never calls sendto(). */
#define W5100S_RTR          200   /* units of 100 us -> 20 ms per try */
#define W5100S_RCR          1     /* retries after the first try */

/* Boot link test on the AI Pico: this many dummy requests to each expert board,
 * one per frame, before the game uses remote experts. */
#define LINKTEST_PACKETS    300   /* 5 s at 60 Hz */

/* The Human Pico colours its ball from the AI's status packet only if one
 * arrived within this many frames; otherwise it draws the ball white. */
#define STATUS_FRESH_FRAMES 10

#endif
