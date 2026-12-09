# Handoff: Pong MoE training (ml/)

_Last updated 2026-12-09._ Everything here is uncommitted and lives in `ml/` only. No Pico builds were done.
Repo rules still apply (`../CLAUDE.md`): never build or flash on this machine, and the Ethernet code is
tutor mode (the student writes it). The ML pipeline was written by Claude at the user's request.

## Goal
Human-vs-AI Pong across two VGA monitors (one 1280 px field), 4 Picos on an Ethernet switch. The AI paddle
is a mixture of experts: Pico A runs trunk + router + head, and each expert runs on its own Pico. Training
happens on the laptop; the Picos only run inference.

**Current question:** does a Pico-deployable MoE split its experts by **role** (aim / emergency / track /
reposition) or by **bounce count**? Changing conditions (gravity, wind, ...) were dropped. Their code is
kept but not trained.

## Decisions so far
- **MoE:** real learned router, top-1 routing with hysteresis (switch only if the new expert's prob is 0.1 higher).
- **Shape:** trunk → h (32 floats) on Pico A; experts have one hidden layer, width 4, float32; the head on
  Pico A outputs 5 moves (±6, ±1.5 px/frame, stay).
- **The trunk never sees the AI paddle.** With it, an earlier target-output model learned
  "target = where my paddle already is" and missed about 85% of balls. A move policy still needs the paddle,
  so it enters once after the trunk: as an input to the expert and the head, and in router A's distance feature.
- **Router inputs are mirror-symmetric** (no raw ball height).
- **Training:** copy an aiming teacher, then 3 DAgger rounds.
- **Hit angle on both paddles** (`hit_angle="replace"`): offset = ball center − paddle center, clamped to
  ±45 px; outgoing vy = |vx| · offset / 45 (C truncating division); 45° max; |vx| ≥ 4 px/frame after a hit;
  the 17/16 speed-up is unchanged.

## Results (details: `runs/split/split_REPORT.md`)
| Router | Split that emerged | Seed stability (NMI) | AI miss |
|---|---|---|---|
| A urgency | toward vs away only | 0.84 | 1.3–2.6% |
| B \|y_u − center\| | **bounce count** (0 / 1 / 2–3) | 0.55 | 1.2–1.7% (one seed 13.6%) |
| C both | unstable | 0.20 | 2.1–4.8% |

- No within-approach role split (aim/track/emergency) in any run. Top/bottom NMI was 0 everywhere.
- **Capacity:** a single width-4 expert misses 11.4% of balls; 3 experts at width 4 miss 2.6%. From width 8 up, one expert suffices.
- 3-bounce crossings are missed 24–48% by every model.
- **Recommended:** router B, width 4, hysteresis 0.1. Deploy a seed with a clean split. Best so far:
  `runs/split/B_w4_s2` (1.7% miss, all 3 experts used). Replay: `runs/split/B_w4_s2/preview.gif`.

## Must match on the Pico (or retrain)
| Setting | Value used in training | Where |
|---|---|---|
| Field | 1280×480, ball 12, paddle 80×6, paddles 10 px from the edges | `pongml/config.py` PhysicsConfig |
| Max contact offset | **45** (= 40 + 6 − 1) | `physics.max_offset` |
| Ball speeds | spawn \|vx\| 4–6 px/frame, \|vy\| ≤ 3; min \|vx\| after a hit 4; cap 16 px/frame | `pongml/split/config.py` split_physics |
| Fixed point | positions Q.5, velocities Q.11, in **32-bit** (`fix11_5` overflows above 1023 px) | |
| AI moves | ±192 / ±48 in Q.5 (6 / 1.5 px/frame); the move from frame t is applied at t+1 | `split/config.py`, `split/env.py` |

A sibling session's Pico hit-angle code showed `MAX_OFFSET` as 40. Its own formula gives 45 with these
sizes, so check `pong_ethernet.c`.

## Layout
- `pongml/physics.py`: vectorized integer physics, the hit angle, and `predict_arrival` (also returns bounces and time).
  Tested to match `pong_test.c` exactly in pong_test mode.
- `pongml/split/`: `config.py`, `env.py` (arena, aiming teacher, angled human, labels), `model.py`
  (the deployable MoE), `train.py` (play + DAgger), `evaluate.py` (NMI, ARI, tables), `preview.py`.
- `run_split.py`: `train NAME...`, `eval NAME...`, `report`. Run names are listed in `README.md`.
- `runs/split/summary.md` is the hand-written verdict, prepended to the generated report.
- Old changing-conditions code: `pongml/{conditions,agents,rollout,model,train,evaluate,preview}.py` and
  `run_experiments.py`. Partial outputs from the stopped condition runs are in `runs/_conditions_stopped/`.

## Run
```bash
cd ml && uv sync && uv run pytest        # 31 tests
uv run python run_split.py train B_w4_s3 B_w4_s4
uv run python run_split.py report
```
One run takes about 3–4 min on the M1. 3 processes with `OMP_NUM_THREADS=2` in parallel work well.
The shell is zsh: `$var` holding several names doesn't split into words, so pass run names literally.

## Open / next
1. **Export not done:** weights → C header, plus a check that float inference on the Pico matches PyTorch. Nothing for this exists yet.
2. More seeds for router B. Stability is only 0.55; pick the deployable seed from 5+.
3. Optional guided run: `guided_role_w4_s0` (fading MI nudge toward role) to see whether aim/track/emergency can be separated at all.
4. Optional: dead experts appeared in 3 of 9 runs. Try a higher `lb_coef`.
5. The physics isn't formally agreed with the team. The faster ball and sharper scripted human were Claude's choices (see the report caveats).
6. The Ethernet link is still the critical path for the whole demo (`../.claude/handoff-ethernet.md`).
