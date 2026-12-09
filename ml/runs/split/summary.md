## Summary

**Which split emerged?** It depends on what the router is allowed to see.

| Router inputs | What the experts split on | Stable across 3 seeds? | AI miss |
|---|---|---|---|
| A: urgency (time to arrival, distance to target, toward/away, closeness) | **toward vs away**: one expert takes every "ball moving away" frame; the others share the approaching frames, partly by bounce count | yes (seed NMI 0.84) | 1.3–2.6% |
| B: \|y_u − center\| + toward/away | **bounce count**: 0 bounces, 1 bounce and 2–3 bounces go to different experts (cleanest in B_w4_s2) | partly (seed NMI 0.55) | 1.2–1.7%, one bad seed at 13.6% |
| C: A + B | a different mix each seed: bounce in one, toward/away in another, one expert unused in a third | no (seed NMI 0.20) | 2.1–4.8% |

- **A role split in the full sense never emerged.** Among approaching frames, aim, track and emergency were not separated in any run (NMI ≤ 0.13). The only "role" split is ball toward vs away. That split is real and very stable, but it's the dull one: one expert just drifts the paddle back to the middle.
- **A bounce split did emerge, without any nudge**, when the router saw \|y_u − center\| (variant B). In B_w4_s2, frames with 0 bounces left go 87% to E0, frames with 1 bounce 93% to E2, and frames with 2–3 bounces 100% to E1. It's emergent, but it only half-repeats across seeds. B_w4_s0 merged 0–1 bounces into one expert and gave 2–3 bounces to the "away" expert; B_w4_s1 split 0 vs 1–3 bounces and played badly.
- **Top/bottom: zero everywhere** (NMI 0.00 in all runs). Mirror-symmetric router inputs work as intended.
- **Guided runs were not needed**: emergent runs show a clean bounce split (B) and a clean toward/away split (A). A guided role run (nudging aim/track/emergency apart) is the open experiment if you want the within-approach role split.

**Capacity.** At expert width 2–4, a single expert misses 11–12% of balls, mostly 1–2-bounce crossings (13–16% misses). Three width-4 experts miss 2.6% (about 1% on 0–2 bounces). From width 8 up, a single expert alone is fine (2–8%, noisy). So **width 4** is where the MoE clearly earns its keep. 3-bounce crossings are rare (about 4–5%) and every model misses 24–48% of them (the teacher misses none). Nothing here solves them.

**Recommended configuration:** router B, expert width 4, top-1 with hysteresis margin 0.1. Train 3+ seeds and deploy the one with a clean bounce split and a low miss rate (here B_w4_s2: 1.7% miss, all 3 experts used, about 1.9 switches per crossing). Each expert is 1.2 KB of float32 weights; each frame sends 132 bytes to the expert and 128 back. If seed-to-seed stability matters more than the bounce story, router A is the safe choice, but its split is mostly toward vs away.

**Caveats, stated plainly**
- One seed per capacity point. The single-expert results aren't monotonic (width 8 at 2.3% beats width 32 at 8.1%), so seed noise is about as large as some of the gaps.
- The "needed a rush" per-crossing column isn't informative: almost every crossing has at least one emergency frame in the model's own play, so the "no" group is tiny.
- In 3 of 9 runs only 2 experts were used (A_w4_s1, B_w4_s0, C_w4_s2). The load-balancing weight (0.05) doesn't prevent that.
- Physics choices made for these runs that weren't in the spec: the ball is faster than in pong_test (spawn 4–6 px/frame, at least 4 px/frame after a paddle hit, cap 16 px/frame), because otherwise the slow paddle speed always has time and "emergency" never happens. The scripted human is also sharper than before, so rallies last.
- The trunk doesn't see the AI paddle. A move policy has to know where its paddle is, though, so the paddle position enters once, after the trunk: as an input to the expert and the head, and in router A's distance feature.
