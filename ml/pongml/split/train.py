"""Rollouts and training for the split experiments.

Round 0 copies the teacher; later rounds are DAgger (the model plays, the
teacher labels what the model actually ran into). The model's expert
choice always goes through the same hysteresis the Pico would use.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import SplitConfig
from .env import Arena, AimingTeacher, N_MOVES, LABELS, ROLES
from .model import SplitMoE


def build_model(sc: SplitConfig, router_noise=None):
    in_dim = 4 * sc.history + 1
    return SplitMoE(in_dim, sc.physics.field_h, sc.physics.ball_size, sc.aim_frames,
                    trunk=sc.trunk, h_dim=sc.h_dim, n_experts=sc.n_experts,
                    expert_width=sc.expert_width, router=sc.router,
                    router_hidden=sc.router_hidden,
                    router_noise=sc.router_noise if router_noise is None else router_noise)


def hysteresis_pick(probs, cur, margin):
    """Switch to the best expert only if it beats the current one by margin."""
    best = probs.argmax(1)
    if cur is None:
        return best
    gain = probs.gather(1, best[:, None])[:, 0] - probs.gather(1, cur[:, None])[:, 0]
    return torch.where(gain > margin, best, cur)


@torch.no_grad()
def play(sc: SplitConfig, model=None, beta=1.0, games=None, frames=None, seed=0,
         record=True, drop=None, hysteresis=None):
    """Play games; beta = share of games driven by the teacher."""
    games, frames = games or sc.games, frames or sc.frames
    margin = sc.hysteresis if hysteresis is None else hysteresis
    rng = np.random.default_rng(seed)
    ar = Arena(games, sc, rng)
    teacher = AimingTeacher(games, sc)
    by_teacher = rng.random(games) < beta if model is not None else np.ones(games, bool)
    pending = np.full(games, 2, dtype=np.int64)
    rec = {k: [] for k in ("obs", "pad", "move", "labels", "aux", "coming", "expert", "top_p")}
    cur = None
    switches = 0
    # per-crossing outcome at the AI side, by wall bounces and by "needed a rush"
    by_b = np.zeros((4, 2), dtype=np.int64)        # [bounces, (hit, miss)]
    by_em = np.zeros((2, 2), dtype=np.int64)       # [had emergency, (hit, miss)]
    em_flag = np.zeros(games, dtype=bool)
    if model is not None:
        model.eval()
    for _ in range(frames):
        ev = ar.step(pending)
        end = ev["right_hit"] | ev["right_out"]
        if end.any():
            b = np.clip(ev["cross_walls"][end], 0, 3)
            miss = ev["right_out"][end].astype(np.int64)
            np.add.at(by_b, (b, miss), 1)
            np.add.at(by_em, (em_flag[end].astype(np.int64), miss), 1)
        em_flag &= ~(end | ev["left_hit"] | ev["respawn"])
        teacher.invalidate(ev["respawn"] | ev["right_hit"] | ev["left_hit"])
        t_move, labels, aux, coming = teacher.act(ar)
        em_flag |= labels[:, 0] == 1
        o, p = ar.obs(), ar.paddle_input()
        if model is not None:
            ot, pt = torch.from_numpy(o), torch.from_numpy(p)
            _, info = model(ot, pt, drop=drop)
            new = hysteresis_pick(info["probs"], cur, margin)
            if cur is not None:
                switches += int((new != cur).sum())
            cur = new
            moves, info2 = model(ot, pt, force=cur, drop=drop)
            s_move = moves.argmax(1).numpy()
            pending = np.where(by_teacher, t_move, s_move)
            if record:
                rec["expert"].append(cur.numpy().astype(np.int8))
                rec["top_p"].append(info["probs"].max(1).values.numpy().astype(np.float16))
        else:
            pending = t_move
        if record:
            rec["obs"].append(o); rec["pad"].append(p)
            rec["move"].append(t_move.astype(np.int8)); rec["labels"].append(labels.astype(np.int8))
            rec["aux"].append(aux); rec["coming"].append(coming)
    st = dict(ar.stats)
    st["ai_miss_rate"] = st["hu_points"] / max(1, st["hu_points"] + st["ai_hits"])
    st["hu_miss_rate"] = st["ai_points"] / max(1, st["ai_points"] + st["hu_hits"])
    crossings = st["ai_hits"] + st["hu_hits"] + st["ai_points"] + st["hu_points"]
    st["crossings"] = crossings
    st["switches"] = switches
    st["switches_per_crossing"] = switches / max(1, crossings)
    st["bounce_count_change_rate"] = ar.cross_diff / max(1, ar.cross_diff + ar.cross_same)
    st["miss_by_bounces"] = {str(b): [int(by_b[b].sum()), float(by_b[b, 1] / max(1, by_b[b].sum()))]
                             for b in range(4)}
    st["miss_by_emergency"] = {k: [int(by_em[i].sum()), float(by_em[i, 1] / max(1, by_em[i].sum()))]
                               for i, k in enumerate(("no", "yes"))}
    data = None
    if record:
        data = {k: np.stack(v) for k, v in rec.items() if v}       # (T, G, ...)
    return data, st


def _flat(data):
    """(T, G, ...) -> (T*G, ...), plus index of the same game's previous frame."""
    T, G = data["move"].shape[:2]
    flat = {k: v.reshape(T * G, *v.shape[2:]) for k, v in data.items()}
    idx = np.arange(T * G)
    prev = np.where(idx >= G, idx - G, -1)
    return flat, prev


def mutual_info_soft(probs, label, n_label):
    eps = 1e-8
    one = F.one_hot(label, n_label).float()
    counts = one.sum(0)
    p_e_l = (one.T @ probs) / (counts[:, None] + eps)
    pi = counts / counts.sum()
    p_e = probs.mean(0)
    h_e = -(p_e * (p_e + eps).log()).sum()
    h_e_l = -(pi[:, None] * p_e_l * (p_e_l + eps).log()).sum()
    return h_e - h_e_l


def train(sc: SplitConfig, out_dir, log_every=True):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(sc.to_dict(), indent=2))
    torch.manual_seed(sc.seed)
    rng = np.random.default_rng(sc.seed)
    model = build_model(sc)
    opt = torch.optim.Adam(model.parameters(), lr=sc.lr)
    store = []          # list of flat dicts
    log, rounds = [], []
    t0 = time.time()
    epoch = 0
    for r in range(sc.rounds):
        beta = 1.0 if r == 0 else (0.5 ** r if r < sc.rounds - 1 else 0.0)
        data, st = play(sc, None if r == 0 else model, beta=beta, seed=sc.seed * 1000 + r)
        flat, prev = _flat(data)
        store.append((flat, prev))
        st.update(round=r, beta=beta, seconds=round(time.time() - t0, 1))
        rounds.append(st)
        print(f"[{sc.name}] round {r} beta {beta:.2f} AI miss {st['ai_miss_rate']:.3f} "
              f"({st['seconds']} s)", flush=True)
        # concatenate everything collected so far
        offs, X, P, M, A, C, L, PV = 0, [], [], [], [], [], [], []
        for f, pv in store:
            X.append(f["obs"]); P.append(f["pad"]); M.append(f["move"]); A.append(f["aux"])
            C.append(f["coming"]); L.append(f["labels"])
            PV.append(np.where(pv >= 0, pv + offs, -1)); offs += len(f["move"])
        X = torch.from_numpy(np.concatenate(X)); P = torch.from_numpy(np.concatenate(P))
        M = torch.from_numpy(np.concatenate(M).astype(np.int64))
        A = torch.from_numpy(np.concatenate(A)); C = torch.from_numpy(np.concatenate(C))
        L = torch.from_numpy(np.concatenate(L).astype(np.int64)); PV = np.concatenate(PV)
        freq = torch.bincount(M, minlength=N_MOVES).float() + 1
        w = (freq / freq.sum()) ** -0.5
        w = w / (w * freq / freq.sum()).sum()
        valid = np.nonzero(PV >= 0)[0]
        for _ in range(sc.epochs_per_round):
            epoch_row = _epoch(model, opt, sc, X, P, M, A, C, L, PV, valid, w, epoch, rng)
            log.append(epoch_row)
            if log_every:
                print("  " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                                       for k, v in epoch_row.items()), flush=True)
            epoch += 1
    torch.save(model.state_dict(), out / "model.pt")
    (out / "train_log.json").write_text(json.dumps(dict(epochs=log, rounds=rounds,
                                                        sizes=model.sizes()), indent=2))
    return model


def _epoch(model, opt, sc, X, P, M, A, C, L, PV, valid, w, epoch, rng):
    model.train()
    guide = 0.0
    if sc.guide_coef > 0:
        guide = sc.guide_coef * max(0.0, 1.0 - epoch / max(1, sc.guide_fade_epochs))
    gl = {"role": (0, len(ROLES)), "bounce": (1, 5)}.get(sc.guide_label)
    perm = valid[rng.permutation(len(valid))]
    tot, steps = {}, 0
    for i in range(0, len(perm), sc.batch):
        b = torch.from_numpy(perm[i:i + sc.batch])
        bp = torch.from_numpy(PV[perm[i:i + sc.batch]])
        xb = torch.cat([X[b], X[bp]]); pb = torch.cat([P[b], P[bp]])
        moves, info = model(xb, pb)
        n = len(b)
        moves = moves[:n]
        probs, prev_probs = info["probs"][:n], info["probs"][n:]
        aux = info["aux"][:n]
        ce = F.cross_entropy(moves, M[b], weight=w)
        cm = C[b].float()
        aux_l = (F.smooth_l1_loss(aux, A[b], beta=0.05, reduction="none").sum(1) * cm).sum() \
            / cm.sum().clamp(min=1)
        E = model.n_experts
        f = F.one_hot(probs.argmax(1), E).float().mean(0)
        lb = E * (f * probs.mean(0)).sum()
        switch = 0.5 * (probs - prev_probs).abs().sum(1).mean()
        sharp = -(probs * (probs + 1e-8).log()).sum(1).mean()
        loss = ce + sc.aux_coef * aux_l + sc.lb_coef * lb + sc.switch_coef * switch \
            + sc.sharp_coef * sharp
        if guide > 0 and gl:
            col, k = gl
            loss = loss - guide * mutual_info_soft(probs, L[b][:, col], k)
        opt.zero_grad()
        loss.backward()
        opt.step()
        acc = (moves.argmax(1) == M[b]).float().mean().item()
        for k_, v in dict(ce=ce.item(), acc=acc, aux=aux_l.item(), lb=lb.item(),
                          switch=switch.item(), entropy=sharp.item()).items():
            tot[k_] = tot.get(k_, 0.0) + v
        steps += 1
    row = {"epoch": epoch}
    row.update({k: v / steps for k, v in tot.items()})
    row["guide"] = guide
    return row


def load(run_dir):
    from ..config import PhysicsConfig, HumanConfig
    run_dir = Path(run_dir)
    d = json.loads((run_dir / "config.json").read_text())
    d["physics"] = PhysicsConfig(**d["physics"])
    d["human"] = HumanConfig(**d["human"])
    d["trunk"] = tuple(d["trunk"])
    sc = SplitConfig(**d)
    model = build_model(sc)
    model.load_state_dict(torch.load(run_dir / "model.pt"))
    model.eval()
    return sc, model
