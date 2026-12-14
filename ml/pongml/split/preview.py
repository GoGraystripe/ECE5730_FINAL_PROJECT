"""Replay GIF for a split run: ball colored by the expert in charge (after
hysteresis), router bars, and the teacher's role label for reference.

    uv run python -m pongml.split.preview runs/split/C_w4_s0
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from .env import Arena, AimingTeacher, ROLES
from .train import hysteresis_pick, load

COLORS = ["#e4572e", "#29a3a3", "#f3a712"]


@torch.no_grad()
def record(sc, model, frames, seed):
    ar = Arena(1, sc, np.random.default_rng(seed))
    teacher = AimingTeacher(1, sc)
    pending = np.full(1, 2, dtype=np.int64)
    cur, rows = None, []
    c = sc.physics
    for _ in range(frames):
        ev = ar.step(pending)
        teacher.invalidate(ev["respawn"] | ev["right_hit"] | ev["left_hit"])
        _, labels, _, _ = teacher.act(ar)
        o, p = torch.from_numpy(ar.obs()), torch.from_numpy(ar.paddle_input())
        _, info = model(o, p)
        cur = hysteresis_pick(info["probs"], cur, sc.hysteresis)
        moves, _ = model(o, p, force=cur)
        pending = moves.argmax(1).numpy()
        rows.append(dict(x=int(ar.x[0] >> c.pos_frac), y=int(ar.y[0] >> c.pos_frac),
                         ai=int(ar.ai_y[0]), hu=int(ar.hu_y[0]),
                         probs=info["probs"][0].numpy().copy(), expert=int(cur[0]),
                         role=ROLES[int(labels[0, 0])], bounce=int(labels[0, 1]),
                         score=(ar.stats["ai_points"], ar.stats["hu_points"])))
    return rows


def render(sc, rows, path, stride=2, fps=30):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Rectangle

    c = sc.physics
    E = len(rows[0]["probs"])
    fig = plt.figure(figsize=(12, 3.6), facecolor="black")
    ax = fig.add_axes([0.01, 0.05, 0.78, 0.82])
    bx = fig.add_axes([0.83, 0.15, 0.15, 0.6])
    ax.set_xlim(0, c.field_w); ax.set_ylim(c.field_h, 0)
    ax.set_facecolor("black"); ax.set_xticks([]); ax.set_yticks([])
    ax.axvline(c.field_w / 2, color="#333", lw=1, ls="--")
    ax.axhline(0.5, color="white", lw=1); ax.axhline(c.field_h - 0.5, color="white", lw=1)
    ball = Rectangle((0, 0), c.ball_size, c.ball_size, color="white")
    hu = Rectangle((c.paddle_x, 0), c.paddle_w, c.paddle_h, color="#7fd17f")
    ai = Rectangle((c.field_w - c.paddle_x - c.paddle_w, 0), c.paddle_w, c.paddle_h, color="white")
    for p in (ball, hu, ai):
        ax.add_patch(p)
    if c.fixed_bumper:
        ax.add_patch(Rectangle(((c.field_w - c.bumper_w) / 2, (c.field_h - c.bumper_h) / 2),
                               c.bumper_w, c.bumper_h, color="#888"))
    title = ax.set_title("", color="white", fontsize=11, loc="left")
    bars = bx.bar(range(E), np.zeros(E), color=COLORS[:E])
    bx.set_ylim(0, 1); bx.set_facecolor("black")
    bx.set_xticks(range(E), [f"E{i}" for i in range(E)], color="white")
    bx.tick_params(colors="white"); bx.set_title("router", color="white")

    def draw(i):
        r = rows[i * stride]
        ball.set_xy((r["x"], r["y"])); ball.set_color(COLORS[r["expert"]])
        hu.set_y(r["hu"]); ai.set_y(r["ai"])
        for b, p in zip(bars, r["probs"]):
            b.set_height(p)
        bl = "away" if r["bounce"] == 4 else f"{r['bounce']} bounces left"
        title.set_text(f"human {r['score'][1]} : AI {r['score'][0]}   teacher's label: "
                       f"{r['role']}, {bl}   ball color = expert in charge")
        return [ball, hu, ai, title, *bars]

    FuncAnimation(fig, draw, frames=len(rows) // stride).save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--frames", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out")
    a = ap.parse_args()
    sc, model = load(a.run_dir)
    rows = record(sc, model, a.frames, a.seed)
    out = a.out or str(Path(a.run_dir) / "preview.gif")
    render(sc, rows, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
