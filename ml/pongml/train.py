"""Training: copy the teacher, then DAgger rounds.

Round 0: the teacher plays; the model learns to copy its choices.
Round r > 0: the model plays (mixed with the teacher, less each round),
the teacher labels every frame the model actually got into, and the model
retrains on everything collected so far. This fixes the classic copying
problem: the model drifting into situations the teacher never visits.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import RunConfig
from .model import MoEPolicy, load_balance_loss, routing_mutual_info
from .rollout import obs_dim, rollout


def build_model(rc: RunConfig):
    return MoEPolicy(obs_dim(rc), n_experts=rc.n_experts, expert_hidden=rc.expert_hidden,
                     trunk=rc.trunk, top_k=rc.top_k, router_noise=rc.router_noise,
                     n_out=1 if rc.output == "target" else 3)


def loss_weight(rc, x):
    """Per-sample weight from the observation (current ball x and vx)."""
    bx, bvx = x[:, 0], x[:, 2]
    w = torch.where(bvx > 0, 1.0 + rc.near_weight * bx, torch.full_like(bx, rc.receding_weight))
    return w / w.mean()


def task_loss(rc, out, y_act, y_tgt, x):
    """Returns (loss, accuracy-like metric).
    target: weighted Huber loss on the 0..1 target; metric = mean error in px.
    action: cross-entropy; metric = fraction matching the teacher."""
    if rc.output == "target":
        err = out[:, 0] - y_tgt
        per = F.smooth_l1_loss(out[:, 0], y_tgt, beta=0.02, reduction="none")
        loss = (per * loss_weight(rc, x)).mean()
        return loss, err.abs().mean().item() * rc.physics.field_h
    return F.cross_entropy(out, y_act), (out.argmax(1) == y_act).float().mean().item()


def _fit(model, opt, X, Y, T, C, rc, n_cond, epoch0, log, rng):
    n = len(X)
    for ep in range(rc.epochs_per_round):
        e = epoch0 + ep
        nudge = rc.nudge_coef * max(0.0, 1.0 - e / max(1, rc.nudge_fade_epochs))
        perm = torch.from_numpy(rng.permutation(n))
        model.train()
        tot = dict(ce=0.0, lb=0.0, mi=0.0, acc=0.0)
        steps = 0
        for i in range(0, n, rc.batch):
            b = perm[i:i + rc.batch]
            logits, aux = model(X[b])
            ce, metric = task_loss(rc, logits, Y[b], T[b], X[b])
            lb = load_balance_loss(aux["probs"], aux["top_idx"], model.n_experts)
            mi = routing_mutual_info(aux["probs"], C[b], n_cond)
            loss = ce + rc.lb_coef * lb - nudge * mi
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot["ce"] += ce.item()
            tot["lb"] += lb.item()
            tot["mi"] += mi.item()
            tot["acc"] += metric
            steps += 1
        row = {k: v / steps for k, v in tot.items()}
        row.update(epoch=e, nudge=nudge, samples=n)
        log.append(row)
        name = "err_px" if rc.output == "target" else "acc"
        print(f"  epoch {e:2d}  loss {row['ce']:.4f}  {name} {row['acc']:.3f}  "
              f"lb {row['lb']:.3f}  mi {row['mi']:.3f}  nudge {nudge:.3f}", flush=True)


def train(rc: RunConfig, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(rc.to_dict(), indent=2))
    torch.manual_seed(rc.seed)
    rng = np.random.default_rng(rc.seed)
    model = build_model(rc)
    opt = torch.optim.Adam(model.parameters(), lr=rc.lr)
    n_cond = len(rc.schedule.conditions)
    log, rounds_log = [], []
    Xs, Ys, Ts, Cs = [], [], [], []
    t0 = time.time()
    for r in range(rc.rounds):
        beta = 1.0 if r == 0 else 0.5 ** r if r < rc.rounds - 1 else 0.0
        seed = rc.seed * 1000 + r
        data, st = rollout(rc, model=None if r == 0 else model, beta=beta, seed=seed)
        Xs.append(data["obs"]); Ys.append(data["label"]); Cs.append(data["feat"][:, 0])
        Ts.append(data["target"])
        st.update(round=r, beta=beta, seconds=round(time.time() - t0, 1))
        rounds_log.append(st)
        print(f"[{rc.name}] round {r}  beta {beta:.2f}  "
              f"AI miss {st['ai_miss_rate']:.3f}  ({st['seconds']} s)", flush=True)
        X = torch.from_numpy(np.concatenate(Xs))
        Y = torch.from_numpy(np.concatenate(Ys).astype(np.int64))
        T = torch.from_numpy(np.concatenate(Ts))
        C = torch.from_numpy(np.concatenate(Cs).astype(np.int64))
        _fit(model, opt, X, Y, T, C, rc, n_cond, r * rc.epochs_per_round, log, rng)
    torch.save(model.state_dict(), out / "model.pt")
    (out / "train_log.json").write_text(json.dumps(dict(epochs=log, rounds=rounds_log,
                                                        sizes=model.sizes()), indent=2))
    return model


def load(run_dir):
    run_dir = Path(run_dir)
    d = json.loads((run_dir / "config.json").read_text())
    rc = config_from_dict(d)
    model = build_model(rc)
    model.load_state_dict(torch.load(run_dir / "model.pt"))
    model.eval()
    return rc, model


def config_from_dict(d):
    from .config import PhysicsConfig, ScheduleConfig, HumanConfig
    d = dict(d)
    d["physics"] = PhysicsConfig(**d["physics"])
    d["schedule"] = ScheduleConfig(**d["schedule"])
    d["human"] = HumanConfig(**d["human"])
    d["trunk"] = tuple(d["trunk"])
    return RunConfig(**d)
