"""Render a replay GIF of a trained model playing the scripted human.

    uv run python -m pongml.preview runs/conditions            # -> runs/conditions/preview.gif
    uv run python -m pongml.preview runs/conditions --frames 1800 --seed 3

The ball is colored by the expert handling it; bars show the router's
probabilities each frame; the banner shows the current condition. This is
a stand-in for the VGA demo, so you can judge it before the hardware works.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from .rollout import Arena, model_action
from .train import load

COLORS = ["#e4572e", "#29a3a3", "#f3a712", "#a8c686", "#9b5de5", "#669bbc"]


@torch.no_grad()
def record(rc, model, frames, seed):
    a = Arena(1, rc, np.random.default_rng(seed))
    pending = np.ones(1, dtype=np.int64)
    rows = []
    for _ in range(frames):
        a.step(pending)
        out, aux = model(torch.from_numpy(a.obs()))
        pending = model_action(rc, out, a.ai_y)
        c = rc.physics
        rows.append(dict(
            x=int(a.x[0] >> c.pos_frac), y=int(a.y[0] >> c.pos_frac),
            ai=int(a.ai_y[0]), hu=int(a.hu_y[0]),
            probs=aux["probs"][0].numpy().copy(), expert=int(aux["top_idx"][0, 0]),
            cond=rc.schedule.conditions[int(a.sched.label[0])],
            bumper=bool(a.sched.params["b"][0]),
            target=float(out[0, 0]) * c.field_h if rc.output == "target" else None,
            score=(a.ai_points, a.hu_points)))
    return rows


def render(rc, rows, path, stride=2, fps=30):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Rectangle

    c = rc.physics
    E = len(rows[0]["probs"])
    fig = plt.figure(figsize=(12, 3.6), facecolor="black")
    ax = fig.add_axes([0.01, 0.05, 0.78, 0.82])
    bx = fig.add_axes([0.83, 0.15, 0.15, 0.6])
    ax.set_xlim(0, c.field_w); ax.set_ylim(c.field_h, 0)
    ax.set_facecolor("black"); ax.set_xticks([]); ax.set_yticks([])
    ax.axvline(c.field_w / 2, color="#333", lw=1, ls="--")      # monitor seam
    ax.axhline(0.5, color="white", lw=1)                         # top wall
    ax.axhline(c.field_h - 0.5, color="white", lw=1)             # bottom wall
    ball = Rectangle((0, 0), c.ball_size, c.ball_size, color="white")
    hu = Rectangle((c.paddle_x, 0), c.paddle_w, c.paddle_h, color="#7fd17f")
    ai = Rectangle((c.field_w - c.paddle_x - c.paddle_w, 0), c.paddle_w, c.paddle_h, color="white")
    bump = Rectangle(((c.field_w - c.bumper_w) / 2, (c.field_h - c.bumper_h) / 2),
                     c.bumper_w, c.bumper_h, color="#888", visible=False)
    for p in (ball, hu, ai, bump):
        ax.add_patch(p)
    tgt, = ax.plot([], [], color="white", lw=1, alpha=0.5)
    title = ax.set_title("", color="white", fontsize=12, loc="left")
    bars = bx.bar(range(E), np.zeros(E), color=[COLORS[i % len(COLORS)] for i in range(E)])
    bx.set_ylim(0, 1); bx.set_facecolor("black")
    bx.set_xticks(range(E), [f"E{i}" for i in range(E)], color="white")
    bx.tick_params(colors="white"); bx.set_title("router", color="white")

    def draw(i):
        r = rows[i * stride]
        ball.set_xy((r["x"], r["y"])); ball.set_color(COLORS[r["expert"] % len(COLORS)])
        hu.set_y(r["hu"]); ai.set_y(r["ai"]); bump.set_visible(r["bumper"])
        if r["target"] is not None:
            x0 = c.field_w - c.paddle_x - c.paddle_w - 30
            tgt.set_data([x0, x0 + 20], [r["target"], r["target"]])
        for b, p in zip(bars, r["probs"]):
            b.set_height(p)
        title.set_text(f"{r['cond'].upper()}   human {r['score'][1]} : AI {r['score'][0]}"
                       f"    ball color = expert in charge")
        return [ball, hu, ai, bump, tgt, title, *bars]

    anim = FuncAnimation(fig, draw, frames=len(rows) // stride, blit=False)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--frames", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out")
    args = ap.parse_args()
    rc, model = load(args.run_dir)
    # change conditions faster than in training so one GIF shows several
    rc.schedule.phase_min, rc.schedule.phase_max = 300, 400
    rows = record(rc, model, args.frames, args.seed)
    out = args.out or str(Path(args.run_dir) / "preview.gif")
    render(rc, rows, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
