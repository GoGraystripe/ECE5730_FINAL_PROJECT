"""Evaluation: how well the model plays, and what the router learned.

For one trained model this measures:
  - AI miss rate against the scripted human (overall and per condition)
  - target error in px vs the teacher (per condition)
  - routing table: for each condition, the share of frames sent to each expert
  - mutual information between the chosen expert and each game feature
    (condition, ball approaching, x region, speed, near a wall), in bits.
    This answers "what does the router split on?" with or without conditions.
  - the same play test with top-2, and with each expert removed
"""
import json
from pathlib import Path

import numpy as np
import torch

from .rollout import FEATURE_NAMES, rollout


def mutual_info(a, b):
    """I(a; b) in bits for two non-negative int arrays."""
    joint = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(joint, (a, b), 1)
    joint /= joint.sum()
    pa, pb = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log2(joint[nz] / (pa @ pb)[nz])).sum())


def entropy(a):
    p = np.bincount(a) / len(a)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


@torch.no_grad()
def _target_error(rc, model, data, k=None, drop=None):
    if rc.output != "target":
        return None
    out, _ = model(torch.from_numpy(data["obs"]), k=k, drop=drop)
    return np.abs(out[:, 0].numpy() - data["target"]) * rc.physics.field_h


def play_eval(rc, model, games=512, frames=1500, seed=12345, k=None, drop=None):
    data, st = rollout(rc, model=model, beta=0.0, games=games, frames=frames,
                       seed=seed, k=k, drop=drop)
    res = dict(ai_miss_rate=st["ai_miss_rate"], hu_miss_rate=st["hu_miss_rate"],
               ai_miss_rate_by_cond=st["ai_miss_rate_by_cond"],
               ai_hits=st["ai_hits"], hu_points=st["hu_points"])
    err = _target_error(rc, model, data, k=k, drop=drop)
    names = rc.schedule.conditions
    cond = data["feat"][:, 0].astype(np.int64)
    if err is not None:
        res["target_err_px"] = float(err.mean())
        res["target_err_px_by_cond"] = {n: float(err[cond == i].mean())
                                       for i, n in enumerate(names) if (cond == i).any()}
    route = data["route"].astype(np.int64)
    E = model.n_experts
    table = np.zeros((len(names), E))
    np.add.at(table, (cond, route), 1)
    table = table / np.maximum(table.sum(1, keepdims=True), 1)
    res["routing_table"] = table.round(3).tolist()
    res["expert_share"] = (np.bincount(route, minlength=E) / len(route)).round(3).tolist()
    h = entropy(route)
    res["route_entropy_bits"] = h
    res["route_mi_bits"] = {}
    for j, fname in enumerate(FEATURE_NAMES):
        f = data["feat"][:, j].astype(np.int64)
        res["route_mi_bits"][fname] = mutual_info(route, f) if h > 0 else 0.0
    return res


def full_eval(rc, model, out_dir, games=512, frames=1500):
    out = Path(out_dir)
    report = dict(sizes=model.sizes())
    print(f"[{rc.name}] eval top-{model.top_k}", flush=True)
    report["main"] = play_eval(rc, model, games, frames)
    if model.n_experts > 1:
        print(f"[{rc.name}] eval top-2", flush=True)
        report["top2"] = play_eval(rc, model, games, frames, k=2)
        report["drop"] = {}
        for e in range(model.n_experts):
            print(f"[{rc.name}] eval without expert {e}", flush=True)
            r = play_eval(rc, model, games, frames, drop=[e])
            report["drop"][e] = dict(ai_miss_rate=r["ai_miss_rate"],
                                     target_err_px=r.get("target_err_px"))
    (out / "eval.json").write_text(json.dumps(report, indent=2))
    plot_routing(rc, report["main"], out / "routing.png")
    return report


def teacher_eval(rc, games=512, frames=1500, seed=12345):
    _, st = rollout(rc, model=None, games=games, frames=frames, seed=seed, record=False)
    return dict(ai_miss_rate=st["ai_miss_rate"], hu_miss_rate=st["hu_miss_rate"],
                ai_miss_rate_by_cond=st["ai_miss_rate_by_cond"])


def plot_routing(rc, res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = rc.schedule.conditions
    t = np.array(res["routing_table"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.5 * len(names) + 2.5),
                             gridspec_kw=dict(width_ratios=[1.2, 1]))
    ax = axes[0]
    im = ax.imshow(t, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(t.shape[1]), [f"expert {i}" for i in range(t.shape[1])])
    ax.set_yticks(range(len(names)), names)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            ax.text(j, i, f"{t[i, j]:.2f}", ha="center", va="center",
                    color="white" if t[i, j] > 0.6 else "black", fontsize=9)
    ax.set_title("Share of frames sent to each expert, per condition")
    fig.colorbar(im, ax=ax, fraction=0.04)
    ax = axes[1]
    mi = res["route_mi_bits"]
    ax.barh(list(mi), list(mi.values()), color="#4a7fb5")
    ax.set_xlabel("bits")
    ax.set_title(f"What the routing depends on\n(max possible {res['route_entropy_bits']:.2f} bits)")
    ax.invert_yaxis()
    fig.suptitle(rc.name)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
