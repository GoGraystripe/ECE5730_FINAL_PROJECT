"""Run many games at once and record what the AI saw and what the teacher
would have done.

Timing matches the planned deployment: the AI's action decided from frame t
is applied at frame t+1 (one frame of Ethernet lag).
"""
import numpy as np
import torch

from .agents import Teacher, ScriptedHuman, UP, DOWN, controller
from .conditions import Schedule
from .config import RunConfig
from .physics import Geometry, advance, spawn

N_FEAT = 5   # analysis features recorded per frame (see FEATURE_NAMES)
FEATURE_NAMES = ("condition", "approaching", "x_region", "speed", "near_wall")


def obs_dim(rc: RunConfig):
    pads = 2 if rc.output == "action" else 1
    return 4 * rc.history + pads + (5 if rc.told else 0)


class Arena:
    def __init__(self, n, rc: RunConfig, rng):
        self.rc, self.cfg, self.n, self.rng = rc, rc.physics, n, rng
        self.geo = Geometry(self.cfg)
        self.sched = Schedule(n, rc.schedule, rng)
        self.human = ScriptedHuman(n, rc.human, self.cfg, rng)
        self.x, self.y, self.vx, self.vy = spawn(n, self.cfg, self.geo, rng)
        mid = (self.cfg.field_h - self.cfg.paddle_h) // 2
        self.ai_y = np.full(n, mid, dtype=np.int64)
        self.hu_y = np.full(n, mid, dtype=np.int64)
        self.hist = np.zeros((n, rc.history, 4), dtype=np.float32)
        self._push_hist(fill=True)
        self.ai_points = 0
        self.hu_points = 0
        self.ai_hits = 0
        self.hu_hits = 0
        k = len(rc.schedule.conditions)
        self.ai_hits_by_cond = np.zeros(k, dtype=np.int64)
        self.ai_miss_by_cond = np.zeros(k, dtype=np.int64)

    def _ball_feats(self):
        c = self.cfg
        return np.stack([
            self.x / float((c.field_w) << c.pos_frac),
            self.y / float((c.field_h) << c.pos_frac),
            self.vx / float(c.max_speed),
            self.vy / float(c.max_speed),
        ], axis=1).astype(np.float32)

    def _push_hist(self, fill=False, mask=None):
        f = self._ball_feats()
        if fill:
            self.hist[:] = f[:, None, :]
            return
        self.hist = np.roll(self.hist, 1, axis=1)
        self.hist[:, 0] = f
        if mask is not None and mask.any():
            self.hist[mask] = f[mask][:, None, :]

    def obs(self):
        """What the model sees. In "target" mode the AI's own paddle is left
        out on purpose: the right target doesn't depend on it, and with it
        the model learns the shortcut "target = where my paddle is now"
        (in the teacher's games the paddle usually already sits there)."""
        c = self.cfg
        cols = [(self.hu_y + c.paddle_h / 2) / c.field_h]
        if self.rc.output == "action":
            cols.insert(0, (self.ai_y + c.paddle_h / 2) / c.field_h)
        pads = np.stack(cols, axis=1).astype(np.float32)
        parts = [self.hist.reshape(self.n, -1), pads]
        if self.rc.told:
            parts.append(self.sched.told_features())
        return np.concatenate(parts, axis=1)

    def features(self):
        c = self.cfg
        speed = np.hypot(self.vx, self.vy) / 2048.0
        ycen = (self.y >> c.pos_frac) + c.ball_size / 2
        return np.stack([
            self.sched.label,
            (self.vx > 0).astype(np.int64),
            np.clip((self.x >> c.pos_frac) * 4 // c.field_w, 0, 3),
            np.digitize(speed, [4.0, 8.0]),
            ((ycen < 60) | (ycen > c.field_h - 60)).astype(np.int64),
        ], axis=1)

    def step(self, ai_action):
        """Apply the AI action and advance one frame. Returns event masks."""
        c = self.cfg
        mv = np.where(ai_action == DOWN, c.ai_paddle_speed,
                      np.where(ai_action == UP, -c.ai_paddle_speed, 0))
        self.ai_y = np.clip(self.ai_y + mv, 1, c.field_h - 1 - c.paddle_h)
        self.hu_y = self.human.update(self)
        changed = self.sched.step()
        self.x, self.y, self.vx, self.vy, ev = advance(
            self.x, self.y, self.vx, self.vy, self.sched.params, c, self.geo,
            hu_y=self.hu_y, ai_y=self.ai_y, left="paddle", right=c.right_side)
        out = ev["left_out"] | ev.get("right_out", np.zeros(self.n, bool))
        self.ai_points += int(ev["left_out"].sum())
        self.hu_points += int(ev.get("right_out", np.zeros(1, bool)).sum())
        self.ai_hits += int(ev["right_hit"].sum())
        k, lab = len(self.ai_hits_by_cond), self.sched.label
        self.ai_hits_by_cond += np.bincount(lab[ev["right_hit"]], minlength=k)
        if "right_out" in ev:
            self.ai_miss_by_cond += np.bincount(lab[ev["right_out"]], minlength=k)
        self.hu_hits += int(ev["left_hit"].sum())
        if out.any():
            i = np.nonzero(out)[0]
            x, y, vx, vy = spawn(len(i), c, self.geo, self.rng)
            self.x[i], self.y[i], self.vx[i], self.vy[i] = x, y, vx, vy
            self.human.new_rally(out)
        self._push_hist(mask=out)
        ev["respawn"] = out
        ev["changed"] = changed
        return ev


def model_action(rc, out, paddle_top):
    """Turn the model's output into up/stay/down."""
    if rc.output == "action":
        return out.argmax(1).numpy()
    c = rc.physics
    tgt = out[:, 0].numpy() * c.field_h - c.paddle_h / 2
    return controller(np.rint(tgt).astype(np.int64), paddle_top)


@torch.no_grad()
def rollout(rc: RunConfig, model=None, beta=1.0, games=None, frames=None,
            seed=0, k=None, drop=None, record=True):
    """Play games. beta = fraction of games driven by the teacher
    (the rest by the model). Always records the teacher's label.
    """
    games = games or rc.games
    frames = frames or rc.frames
    rng = np.random.default_rng(seed)
    a = Arena(games, rc, rng)
    teacher = Teacher(games)
    use_teacher = rng.random(games) < beta if model is not None else np.ones(games, bool)
    pending = np.full(games, 1, dtype=np.int64)          # STAY
    obs_l, lab_l, tgt_l, feat_l, route_l = [], [], [], [], []
    c = rc.physics
    if model is not None:
        model.eval()
    for t in range(frames):
        ev = a.step(pending)
        # during a gradual ramp the params change every frame; re-predict
        # every 8 frames then (the label is off by a few px at most)
        cond = a.sched.jump | (ev["changed"] & (t % 8 == 0))
        teacher.invalidate(ev["respawn"] | ev["right_hit"] | cond)
        t_act = teacher.act(a)
        o = a.obs()
        if model is not None:
            out, aux = model(torch.from_numpy(o), k=k, drop=drop)
            s_act = model_action(rc, out, a.ai_y)
            pending = np.where(use_teacher, t_act, s_act)
            if record:
                route_l.append(aux["top_idx"][:, 0].numpy().astype(np.int8))
        else:
            pending = t_act
        if record:
            obs_l.append(o)
            lab_l.append(t_act.astype(np.int8))
            tgt_l.append(teacher.target_label(c))
            feat_l.append(a.features().astype(np.int8))
    stats = dict(ai_points=a.ai_points, hu_points=a.hu_points,
                 ai_hits=a.ai_hits, hu_hits=a.hu_hits, frames=frames * games)
    stats["ai_miss_rate"] = a.hu_points / max(1, a.hu_points + a.ai_hits)
    stats["hu_miss_rate"] = a.ai_points / max(1, a.ai_points + a.hu_hits)
    stats["ai_miss_rate_by_cond"] = {
        n: float(m / max(1, m + h)) for n, m, h in
        zip(rc.schedule.conditions, a.ai_miss_by_cond, a.ai_hits_by_cond)}
    data = None
    if record:
        data = dict(obs=np.concatenate(obs_l), label=np.concatenate(lab_l),
                    target=np.concatenate(tgt_l), feat=np.concatenate(feat_l))
        if route_l:
            data["route"] = np.concatenate(route_l)
    return data, stats
