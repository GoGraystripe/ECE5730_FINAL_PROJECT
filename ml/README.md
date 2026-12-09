# Pong MoE: laptop-side training

This folder trains the AI paddle for human-vs-AI Pong. It covers everything
up to, but not including, exporting weights to C and running them on the
Picos. All training runs on a laptop; the Picos only run the finished model.

## Setup

```bash
cd ml
uv sync
uv run pytest
```

## Run

```bash
uv run python run_experiments.py                     # all experiments, writes runs/REPORT.md
uv run python run_experiments.py --only conditions   # one experiment
uv run python run_experiments.py --quick             # tiny sizes, checks the plumbing
uv run python -m pongml.preview runs/conditions      # replay GIF with routing bars
```

## How it fits together

| File | What it does |
|---|---|
| `pongml/config.py` | Every setting. **The physics isn't agreed yet, so every physics choice is a field here.** |
| `pongml/physics.py` | Ball physics in integer fixed point for many games at once. In `pong_test` mode it matches `pong_test.c`'s `moveBall()` exactly (tested). |
| `pongml/conditions.py` | Condition schedule: gravity, wind, curve, fast, bumper; switches at once or ramps gradually, in random order. |
| `pongml/agents.py` | The teacher (simulates the ball forward and moves to where it will arrive) and a scripted human with lag, aim noise and a speed limit. |
| `pongml/rollout.py` | Runs games and records what the AI saw plus the teacher's answer. The AI's choice from frame t is applied at frame t+1, like the Ethernet delay. |
| `pongml/model.py` | The MoE: trunk → learned router → top-k experts → head. |
| `pongml/train.py` | Copy the teacher, then DAgger rounds (the model plays, the teacher labels what it actually ran into). |
| `pongml/evaluate.py` | Miss rates, routing table, what the routing depends on, top-2, and removing an expert. |
| `pongml/preview.py` | Replay GIF: ball colored by the expert in charge, router bars, condition banner. |

## Model, and how it maps onto the Picos

```
game state -> trunk -> h (32 floats) -> router -> top-1 expert -> h + expert(h) -> head -> paddle target
              \________ Pico A ______/            \_ Pico B/C/D _/            \___ Pico A ___/
```

- Pico A sends `h` (128 bytes) to the chosen expert and gets 32 floats (128 bytes) back.
- The model outputs **where the paddle should go**. A deadband controller on Pico A moves the paddle there.
  The older up/stay/down output is available with `output="action"`.
- In target mode the model does **not** see its own paddle. With it, the model learned the shortcut
  "target = where my paddle already is" (in the teacher's games the paddle usually sits at the target),
  and missed about 85% of balls.

## Physics settings that are placeholders

These are defaults, not decisions. Change them in `PhysicsConfig` / `CONDITION_LIBRARY`.

- One 1280 px field across both monitors. Positions use the `pong_test` Q.5 / Q.11 scaling, but in wider
  integers, because `fix11_5` tops out at 1023 px.
- An AI paddle replaces `pong_test`'s right wall, mirroring the human paddle check.
- Condition strengths: gravity 120, wind −6, curve 24, fast = 1.5× speed, bumper 24×120 px.
- Bumper side hits get an angle kick based on where they hit. Without it, a flat ball can loop forever
  between the bumper and the human paddle, because the paddle never changes `vy`.
- Wind can't slow the ball below 0.5 px/frame sideways, so the ball never stalls.

## Role vs bounce split experiments (current direction)

Fixed physics with paddle hit angle; changing conditions are no longer trained (their code stays).
Code is in `pongml/split/`; results are in `runs/split/split_REPORT.md`.

```bash
uv run python run_split.py train B_w4_s0 B_w4_s1      # train + evaluate named runs
uv run python run_split.py eval cap_single_w4         # re-evaluate a saved model
uv run python run_split.py report                     # rebuild split_REPORT.md
uv run python -m pongml.split.preview runs/split/B_w4_s2
```

Run names: `cap_single_w{W}`, `cap_moe_w{W}`, `{A|B|C}_w{W}_s{seed}`, `guided_{role|bounce}_w{W}_s{seed}`.
