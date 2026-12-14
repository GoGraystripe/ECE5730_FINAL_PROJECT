"""Game runner for the split experiments: fixed physics with hit angle,
an aiming teacher, a scripted human that aims (noisily), 5 paddle moves,
and per-frame labels (used only for evaluation).

Moves: 0 fast up, 1 slow up, 2 stay, 3 slow down, 4 fast down.
The AI's move decided at frame t is applied at frame t+1 (Ethernet lag).
"""
import numpy as np

from ..config import CONDITION_LIBRARY
from ..physics import (Geometry, advance, apply_hit_angle, boost, int_to_pos,
                       predict_arrival, spawn)
from .config import SplitConfig

FAST_UP, SLOW_UP, STAY, SLOW_DOWN, FAST_DOWN = range(5)
N_MOVES = 5
ROLES = ("aim", "emergency", "track", "reposition")
AIM, EMERGENCY, TRACK, REPOSITION = range(4)
LABELS = ("role", "bounce", "half", "direction", "t_bin")
AWAY = 4                       # bounce / t_bin value for "ball moving away"


def normal_params(n):
    return {k: np.full(n, v, dtype=np.int64) for k, v in CONDITION_LIBRARY["normal"].items()}


def move_delta(sc: SplitConfig, move):
    return np.array([-sc.fast, -sc.slow, 0, sc.slow, sc.fast], dtype=np.int64)[move]


def choose_move(sc: SplitConfig, target_top, paddle_top, frames_left):
    """Teacher's movement rule: fast if the slow speed can't get there in
    time, otherwise slow; stay when within one slow step."""
    d = (target_top << 5) - paddle_top            # Q.5 px
    ad = np.abs(d)
    fast = ad > sc.slow * np.maximum(frames_left - 1, 0)
    up = d < 0
    mv = np.where(up, np.where(fast, FAST_UP, SLOW_UP), np.where(fast, FAST_DOWN, SLOW_DOWN))
    return np.where(ad < sc.slow, STAY, mv)


class AimingHuman:
    """Tracks the ball with reaction lag and a speed limit through the
    slide-pot low-pass filter, and aims: each time the ball heads its way it
    picks a contact offset (and so a return angle), plus aim noise."""

    def __init__(self, n, sc: SplitConfig, rng):
        h, self.p, self.rng, self.sc, self.n = sc.human, sc.physics, rng, sc, n
        self.lag = rng.integers(h.lag_min, h.lag_max + 1, n)
        self.speed = rng.integers(h.speed_min, h.speed_max + 1, n)
        self.buf = np.zeros((n, h.lag_max + 1), dtype=np.int64)
        self.offset = np.zeros(n, dtype=np.int64)
        self.new_aim(np.ones(n, bool))

    def new_aim(self, mask):
        k = int(mask.sum())
        if k:
            sc = self.sc
            aim = self.rng.integers(-sc.human_aim_max, sc.human_aim_max + 1, k)
            noise = self.rng.normal(0, sc.human_aim_noise, k)
            self.offset[mask] = np.rint(aim + noise).astype(np.int64)

    def update(self, ar):
        p = self.p
        cy = (ar.y >> p.pos_frac) + p.ball_size // 2
        self.buf = np.roll(self.buf, 1, axis=1)
        self.buf[:, 0] = cy
        seen = self.buf[np.arange(self.n), self.lag]
        coming = ar.vx < 0
        target_c = np.where(coming, seen - self.offset, p.field_h // 2)
        target = target_c - p.paddle_h // 2
        move = np.clip((target - ar.hu_y) >> 2, -self.speed, self.speed)
        return np.clip(ar.hu_y + move, 1, p.field_h - 1 - p.paddle_h)


class Arena:
    def __init__(self, n, sc: SplitConfig, rng):
        self.sc, self.cfg, self.n, self.rng = sc, sc.physics, n, rng
        c = self.cfg
        self.geo = Geometry(c)
        self.prm = normal_params(n)
        self.human = AimingHuman(n, sc, rng)
        self.x, self.y, self.vx, self.vy = spawn(n, c, self.geo, rng)
        mid = (c.field_h - c.paddle_h) // 2
        self.ai_q = np.full(n, mid << c.pos_frac, dtype=np.int64)   # Q.5 paddle top
        self.ai_v = np.zeros(n, dtype=np.int64)
        self.hu_y = np.full(n, mid, dtype=np.int64)
        self.hist = np.zeros((n, sc.history, 4), dtype=np.float32)
        self._push(fill=True)
        self.walls = np.zeros(n, dtype=np.int64)        # wall bounces so far
        self.frame = 0
        self.stats = dict(ai_points=0, hu_points=0, ai_hits=0, hu_hits=0)
        # bounce count per crossing, to check it varies within a rally
        self.cross_walls = np.zeros(n, dtype=np.int64)
        self.last_cross = np.full(n, -1, dtype=np.int64)
        self.cross_same = 0
        self.cross_diff = 0

    @property
    def ai_y(self):
        return self.ai_q >> self.cfg.pos_frac

    def _feats(self):
        c = self.cfg
        return np.stack([self.x / float(c.field_w << c.pos_frac),
                         self.y / float(c.field_h << c.pos_frac),
                         self.vx / float(c.max_speed),
                         self.vy / float(c.max_speed)], axis=1).astype(np.float32)

    def _push(self, fill=False, mask=None):
        f = self._feats()
        if fill:
            self.hist[:] = f[:, None, :]
            return
        self.hist = np.roll(self.hist, 1, axis=1)
        self.hist[:, 0] = f
        if mask is not None and mask.any():
            self.hist[mask] = f[mask][:, None, :]

    def obs(self):
        """Trunk input: ball history and the human paddle. No AI paddle."""
        c = self.cfg
        hu = ((self.hu_y + c.paddle_h / 2) / c.field_h).astype(np.float32)[:, None]
        return np.concatenate([self.hist.reshape(self.n, -1), hu], axis=1)

    def paddle_input(self):
        """AI paddle center, 0..1. Enters only after the trunk (see model.py)."""
        c = self.cfg
        return ((self.ai_y + c.paddle_h / 2) / c.field_h).astype(np.float32)

    def step(self, move):
        c, sc = self.cfg, self.sc
        want = move_delta(sc, move)
        if c.ai_momentum:
            self.ai_v = self.ai_v + np.clip(want - self.ai_v, -c.ai_accel, c.ai_accel)
            self.ai_q = self.ai_q + self.ai_v
        else:
            self.ai_q = self.ai_q + want
        lo, hi = 1 << c.pos_frac, (c.field_h - 1 - c.paddle_h) << c.pos_frac
        hit_edge = (self.ai_q < lo) | (self.ai_q > hi)
        self.ai_q = np.clip(self.ai_q, lo, hi)
        self.ai_v = np.where(hit_edge, 0, self.ai_v)
        self.hu_y = self.human.update(self)
        old_vx = self.vx
        self.x, self.y, self.vx, self.vy, ev = advance(
            self.x, self.y, self.vx, self.vy, self.prm, c, self.geo,
            hu_y=self.hu_y, ai_y=self.ai_y, left="paddle", right="paddle")
        self.walls += ev["wall"]
        self.cross_walls += ev["wall"]
        ev["cross_walls"] = self.cross_walls.copy()    # before any reset below
        paddle = ev["left_hit"] | ev["right_hit"]
        if paddle.any():                                 # a crossing ended
            prev = self.last_cross[paddle]
            cur = self.cross_walls[paddle]
            have = prev >= 0
            self.cross_same += int((prev[have] == cur[have]).sum())
            self.cross_diff += int((prev[have] != cur[have]).sum())
            self.last_cross[paddle] = cur
            self.cross_walls[paddle] = 0
        out = ev["left_out"] | ev["right_out"]
        st = self.stats
        st["ai_points"] += int(ev["left_out"].sum())
        st["hu_points"] += int(ev["right_out"].sum())
        st["ai_hits"] += int(ev["right_hit"].sum())
        st["hu_hits"] += int(ev["left_hit"].sum())
        if out.any():
            i = np.nonzero(out)[0]
            x, y, vx, vy = spawn(len(i), c, self.geo, self.rng,
                                 side=ev["right_out"][i].astype(np.int64))
            self.x[i], self.y[i], self.vx[i], self.vy[i] = x, y, vx, vy
            self.last_cross[i] = -1
            self.cross_walls[i] = 0
        # the human picks a new aim whenever the ball turns toward them
        self.human.new_aim((old_vx >= 0) & (self.vx < 0) | out)
        self._push(mask=out)
        ev["respawn"] = out
        self.frame += 1
        return ev


class AimingTeacher:
    """Perfect-information AI paddle.

    Approaching ball: predicts where and when it reaches the AI face.
      - more than aim_frames away: line up for a center hit (track)
      - within aim_frames: tries aim_candidates contact offsets, simulates
        each return to the human side, and picks a reachable one whose
        return lands farthest from the human paddle (aim)
    Ball moving away: drift back to the middle (reposition).
    Movement: fast only if the slow speed can't make it in time.
    Also produces the per-frame evaluation labels.
    """

    def __init__(self, n, sc: SplitConfig):
        self.sc, self.n = sc, n
        self.valid = np.zeros(n, bool)
        self.aimed = np.zeros(n, bool)
        self.arr_y = np.zeros(n, dtype=np.int64)     # ball top at contact (px)
        self.arr_at = np.zeros(n, dtype=np.int64)    # frame of contact
        self.arr_b = np.zeros(n, dtype=np.int64)     # wall bounces before contact
        self.walls_at = np.zeros(n, dtype=np.int64)
        self.arr_vx = np.zeros(n, dtype=np.int64)
        self.arr_vy = np.zeros(n, dtype=np.int64)
        self.target = np.zeros(n, dtype=np.int64)    # paddle top px

    def invalidate(self, mask):
        self.valid &= ~mask
        self.aimed &= ~mask

    def _predict(self, ar, i):
        y, t, b, found, vx, vy = predict_arrival(
            ar.x[i], ar.y[i], ar.vx[i], ar.vy[i], {k: v[i] for k, v in ar.prm.items()},
            ar.cfg, ar.geo, "right", return_state=True)
        self.arr_y[i], self.arr_b[i] = y, b
        self.arr_at[i] = ar.frame + np.where(found, t, 10_000)
        self.arr_vx[i], self.arr_vy[i] = vx, vy
        self.walls_at[i] = ar.walls[i]
        self.valid[i] = True

    def _aim(self, ar, i):
        """Pick the contact offset for games i (all approaching, near contact)."""
        sc, c, geo = self.sc, ar.cfg, ar.geo
        k = sc.aim_candidates
        offs = np.rint(np.linspace(-sc.aim_span, sc.aim_span, k)).astype(np.int64)
        m = len(i)
        G = np.repeat(i, k)
        O = np.tile(offs, m)
        need = self.arr_y[G] + c.ball_size // 2 - O - c.paddle_h // 2   # paddle top
        left = np.maximum(self.arr_at[G] - ar.frame - 1, 0)
        reach = (np.abs((need << c.pos_frac) - ar.ai_q[G]) <= sc.fast * left) \
            & (need >= 1) & (need <= c.field_h - 1 - c.paddle_h)
        # ball state just after the AI hit with that paddle position
        y0 = int_to_pos(self.arr_y[G], c)
        vx0 = -self.arr_vx[G]
        vx0, vy0 = apply_hit_angle(np.ones(len(G), bool), y0, need, vx0, self.arr_vy[G], c)
        vx0, vy0 = boost(vx0, c), boost(vy0, c)
        x0 = np.full(len(G), geo.r_face, dtype=np.int64)
        land, _, _, ok = predict_arrival(x0, y0, vx0, vy0, normal_params(len(G)), c, geo, "left")
        hu_c = ar.hu_y[G] + c.paddle_h // 2
        dist = np.abs(land + c.ball_size // 2 - hu_c).astype(np.float64)
        score = np.where(reach & ok, dist, -1.0)
        # nothing reachable: go for the center hit anyway (best effort)
        center = (k // 2)
        score = score.reshape(m, k)
        best = score.argmax(1)
        best = np.where(score.max(1) < 0, center, best)
        self.target[i] = need.reshape(m, k)[np.arange(m), best]
        self.aimed[i] = True

    def act(self, ar):
        sc, c = self.sc, ar.cfg
        coming = ar.vx > 0
        need = coming & ~self.valid
        if need.any():
            self._predict(ar, np.nonzero(need)[0])
        left = self.arr_at - ar.frame
        near = coming & (left <= sc.aim_frames)
        todo = near & ~self.aimed
        if todo.any():
            self._aim(ar, np.nonzero(todo)[0])
        track_t = self.arr_y + c.ball_size // 2 - c.paddle_h // 2
        track_t = np.clip(track_t, 1, c.field_h - 1 - c.paddle_h)
        mid = (c.field_h - c.paddle_h) // 2
        tgt = np.where(coming, np.where(self.aimed, self.target, track_t), mid)
        frames_left = np.where(coming, left, 10_000)
        move = choose_move(sc, tgt, ar.ai_q, frames_left)
        # --- evaluation labels ---------------------------------------------
        slow_ok = np.abs((tgt << c.pos_frac) - ar.ai_q) <= sc.slow * np.maximum(left - 1, 0)
        # priority: emergency (slow speed can't make it) > aim > track
        role = np.where(~coming, REPOSITION,
                        np.where(~slow_ok, EMERGENCY, np.where(near, AIM, TRACK)))
        b_left = np.clip(self.arr_b - (ar.walls - self.walls_at), 0, 3)
        bounce = np.where(coming, b_left, AWAY)
        cy = (ar.y >> c.pos_frac) + c.ball_size // 2
        half = (cy >= c.field_h // 2).astype(np.int64)
        tbin = np.where(coming, np.digitize(left, [15, 45, 90]), AWAY)
        labels = np.stack([role, bounce, half, coming.astype(np.int64), tbin], axis=1)
        # --- trunk auxiliary targets (approaching only) ----------------------
        xf = (ar.geo.r_face - ar.x).astype(np.float64)
        vx = np.where(ar.vx == 0, 1, ar.vx).astype(np.float64)
        y_u = cy + (ar.vy / vx) * xf / float(1 << c.pos_frac) * 1.0
        y_u = np.where(coming, y_u, c.field_h / 2)
        aux = np.stack([(y_u - c.field_h / 2) / c.field_h,
                        np.where(coming, np.minimum(left, 600), 0) / 120.0], axis=1)
        return move, labels, aux.astype(np.float32), coming
