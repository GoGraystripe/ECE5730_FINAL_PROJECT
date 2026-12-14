"""Evaluation for the split experiments.

All routing numbers use the expert actually in charge after hysteresis,
like the Pico. Labels come from the simulator and are used only here.
"""
import numpy as np
import torch

from .env import LABELS, ROLES, AWAY
from .train import hysteresis_pick, play


def entropy(a):
    p = np.bincount(a) / len(a)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def mutual_info(a, b):
    joint = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(joint, (a, b), 1)
    joint /= joint.sum()
    pa, pb = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log2(joint[nz] / (pa @ pb)[nz])).sum())


def nmi(a, b):
    """Normalized MI, arithmetic-mean normalization (0 = unrelated, 1 = same split)."""
    ha, hb = entropy(a), entropy(b)
    if ha == 0 or hb == 0:
        return 0.0
    return mutual_info(a, b) / ((ha + hb) / 2)


def ari(a, b):
    """Adjusted Rand index: agreement of two splits, ignoring their numbering."""
    joint = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(joint, (a, b), 1)
    comb = lambda x: x * (x - 1) / 2
    s_ij = comb(joint).sum()
    s_a, s_b = comb(joint.sum(1)).sum(), comb(joint.sum(0)).sum()
    n = comb(len(a))
    exp = s_a * s_b / n
    mx = (s_a + s_b) / 2
    return float((s_ij - exp) / (mx - exp)) if mx != exp else 0.0


def table(expert, label, n_label, n_exp):
    """Rows = label value, columns = expert: share of that label's frames."""
    t = np.zeros((n_label, n_exp))
    np.add.at(t, (label, expert), 1)
    counts = t.sum(1, keepdims=True)
    return (t / np.maximum(counts, 1)).round(3).tolist(), counts[:, 0].astype(int).tolist()


def evaluate(sc, model, games=384, frames=1500, seed=4242):
    data, st = play(sc, model, beta=0.0, games=games, frames=frames, seed=seed)
    f = {k: v.reshape(-1, *v.shape[2:]) for k, v in data.items()}
    E = model.n_experts
    ex = f["expert"].astype(np.int64)
    lab = f["labels"].astype(np.int64)
    coming = lab[:, 3] == 1
    rng = np.random.default_rng(0)
    res = dict(ai_miss_rate=st["ai_miss_rate"], hu_miss_rate=st["hu_miss_rate"],
               switches_per_crossing=st["switches_per_crossing"],
               bounce_count_change_rate=st["bounce_count_change_rate"],
               expert_share=(np.bincount(ex, minlength=E) / len(ex)).round(3).tolist(),
               mean_top_prob=float(f["top_p"].astype(np.float32).mean()),
               miss_by_bounces=st["miss_by_bounces"], miss_by_emergency=st["miss_by_emergency"])
    # what does the routing follow?
    subsets = {"role": (0, slice(None)), "role_approaching": (0, coming),
               "bounce": (1, coming), "half": (2, slice(None)),
               "direction": (3, slice(None)), "t_bin": (4, slice(None))}
    res["nmi"], res["nmi_shuffled"] = {}, {}
    for name, (col, sub) in subsets.items():
        e, l = ex[sub], lab[sub, col]
        res["nmi"][name] = nmi(e, l) if E > 1 else 0.0
        res["nmi_shuffled"][name] = nmi(e, rng.permutation(l)) if E > 1 else 0.0
    res["role_table"], res["role_counts"] = table(ex, lab[:, 0], len(ROLES), E)
    res["bounce_table"], res["bounce_counts"] = table(ex[coming], lab[coming, 1], 4, E)
    # how well the moves match the teacher, per bounce count and per role
    with torch.no_grad():
        moves, _ = model(torch.from_numpy(f["obs"]), torch.from_numpy(f["pad"]),
                         force=torch.from_numpy(ex))
    ok = (moves.argmax(1).numpy() == f["move"]).astype(np.float64)
    res["move_acc"] = float(ok.mean())
    res["move_acc_by_bounce"] = {str(b): float(ok[coming & (lab[:, 1] == b)].mean())
                                 for b in range(4) if (coming & (lab[:, 1] == b)).any()}
    res["move_acc_by_role"] = {r: float(ok[lab[:, 0] == i].mean())
                               for i, r in enumerate(ROLES) if (lab[:, 0] == i).any()}
    res["teacher_emergency_share"] = float((lab[:, 0] == 1).mean())
    return res


@torch.no_grad()
def assignments_on(sc, model, data):
    """Expert in charge for every frame of a fixed recorded dataset (T, G, ...),
    running the hysteresis frame by frame like the Pico."""
    T = data["obs"].shape[0]
    cur, out = None, []
    model.eval()
    for t in range(T):
        _, info = model(torch.from_numpy(data["obs"][t]), torch.from_numpy(data["pad"][t]))
        cur = hysteresis_pick(info["probs"], cur, sc.hysteresis)
        out.append(cur.numpy())
    return np.stack(out).reshape(-1).astype(np.int64)


def common_dataset(sc, games=256, frames=1200, seed=777):
    """Teacher-driven frames every model is compared on (seed stability)."""
    data, _ = play(sc, None, games=games, frames=frames, seed=seed)
    return data


def seed_agreement(assigns):
    """Pairwise NMI and ARI between seeds' expert assignments."""
    names = list(assigns)
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = assigns[names[i]], assigns[names[j]]
            pairs.append(dict(a=names[i], b=names[j], nmi=nmi(a, b), ari=ari(a, b)))
    return pairs
