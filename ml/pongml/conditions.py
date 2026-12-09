"""Condition schedule: which physics condition each game is in, over time.

Each game holds a condition for a random number of frames, then switches
to a different one, either at once or with a gradual ramp. The order is
random, so a model can't learn the sequence.
"""
import numpy as np

from .config import CONDITION_LIBRARY, ScheduleConfig

PARAM_KEYS = ("g", "w", "c", "s", "b")


def param_table(names):
    """(n_conditions, 5) int table of g, w, c, s, b."""
    return np.array([[CONDITION_LIBRARY[n][k] for k in PARAM_KEYS] for n in names],
                    dtype=np.int64)


def param_scale():
    """Per-parameter scale so 'told' inputs land roughly in [-1, 1]."""
    t = param_table(list(CONDITION_LIBRARY)).astype(np.float64)
    t[:, 3] -= 16                     # speed scale: 0 = normal
    s = np.abs(t).max(axis=0)
    s[s == 0] = 1
    return s


class Schedule:
    def __init__(self, n, cfg: ScheduleConfig, rng: np.random.Generator):
        self.cfg, self.rng, self.n = cfg, rng, n
        self.names = list(cfg.conditions)
        self.table = param_table(self.names)
        k = len(self.names)
        self.cur = rng.integers(0, k, n)
        self.nxt = self.cur.copy()
        self.timer = rng.integers(cfg.phase_min, cfg.phase_max + 1, n)
        self.ramp_len = np.zeros(n, dtype=np.int64)
        self.ramp_t = np.zeros(n, dtype=np.int64)
        self.prev_params = None
        self.params = self._compute()

    def _compute(self):
        a = self.table[self.cur]
        b = self.table[self.nxt]
        ramping = self.ramp_len > 0
        wgt = np.where(ramping, self.ramp_t / np.maximum(self.ramp_len, 1), 0.0)
        mix = np.rint(a + (b - a) * wgt[:, None]).astype(np.int64)
        late = wgt >= 0.5
        mix[:, 4] = np.where(late, b[:, 4], a[:, 4])   # bumper is on/off
        self.label = np.where(late, self.nxt, self.cur)
        self.weight = wgt
        return {k: mix[:, i] for i, k in enumerate(PARAM_KEYS)}

    def step(self):
        """Advance one frame. Returns mask of games whose params changed."""
        c, rng, k = self.cfg, self.rng, len(self.names)
        ramping = self.ramp_len > 0
        self.ramp_t = np.where(ramping, self.ramp_t + 1, self.ramp_t)
        done = ramping & (self.ramp_t >= self.ramp_len)
        self.cur = np.where(done, self.nxt, self.cur)
        self.ramp_len = np.where(done, 0, self.ramp_len)
        self.ramp_t = np.where(done, 0, self.ramp_t)

        self.timer = np.where(ramping, self.timer, self.timer - 1)
        start = (~ramping) & (self.timer <= 0)
        if k > 1 and start.any():
            idx = np.nonzero(start)[0]
            shift = rng.integers(1, k, len(idx))         # never the same one
            self.nxt[idx] = (self.cur[idx] + shift) % k
            gradual = rng.random(len(idx)) < c.ramp_prob
            rl = rng.integers(c.ramp_min, c.ramp_max + 1, len(idx))
            self.ramp_len[idx] = np.where(gradual, rl, 1)
            self.ramp_t[idx] = 0
        self.timer = np.where(start, rng.integers(c.phase_min, c.phase_max + 1, self.n),
                              self.timer)
        old = self.params
        self.params = self._compute()
        changed = np.zeros(self.n, dtype=bool)
        for key in PARAM_KEYS:
            changed |= old[key] != self.params[key]
        # "jump": a sudden change (discrete switch, or the bumper toggling),
        # as opposed to the small per-frame steps of a gradual ramp
        self.jump = changed & ((self.ramp_len <= 1) | (old["b"] != self.params["b"]))
        return changed

    def told_features(self):
        t = np.stack([self.params[k] for k in PARAM_KEYS], axis=1).astype(np.float32)
        t[:, 3] -= 16
        return t / param_scale().astype(np.float32)
