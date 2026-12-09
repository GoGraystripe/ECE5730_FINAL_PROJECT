"""The teacher (perfect AI paddle) and the scripted human."""
import numpy as np

from .physics import predict_crossing

UP, STAY, DOWN = 0, 1, 2


class Teacher:
    """Simulates the ball forward under the current condition, finds where
    it will reach the AI paddle, and moves the paddle there.

    The forward simulation is exact (same physics code), so a prediction
    stays valid until something the predictor didn't model happens:
    a respawn, the AI paddle hitting the ball, or the condition changing.
    Those events invalidate the cache; otherwise the old answer is reused.
    """

    def __init__(self, n, deadband=3):
        self.target = np.zeros(n, dtype=np.int64)
        self.valid = np.zeros(n, dtype=bool)
        self.deadband = deadband

    def invalidate(self, mask):
        self.valid &= ~mask

    def act(self, arena):
        need = ~self.valid
        if need.any():
            i = np.nonzero(need)[0]
            prm = {k: v[i] for k, v in arena.sched.params.items()}
            y, found = predict_crossing(arena.x[i], arena.y[i], arena.vx[i], arena.vy[i],
                                        prm, arena.cfg, arena.geo)
            cfg = arena.cfg
            center = (cfg.field_h - cfg.paddle_h) // 2
            self.target[i] = np.where(found, y + cfg.ball_size // 2 - cfg.paddle_h // 2, center)
            # not found within the horizon: wait in the middle until the
            # next event (respawn, hit, condition change) triggers a retry
            self.valid[i] = True
        return controller(self.target, arena.ai_y, self.deadband)

    def target_label(self, cfg):
        """Teacher's paddle-center target, scaled to 0..1 of the field height."""
        return ((self.target + cfg.paddle_h / 2) / cfg.field_h).astype(np.float32)


def controller(target_top, paddle_top, deadband=3):
    """Pico A's paddle controller: step toward the target, with a deadband."""
    d = target_top - paddle_top
    return np.where(d > deadband, DOWN, np.where(d < -deadband, UP, STAY))


class ScriptedHuman:
    """Tracks the ball with reaction lag, aim noise and a speed limit,
    through the same 1/4 low-pass filter pong_test uses on the slide pot.
    Only used so training data has realistic rallies."""

    def __init__(self, n, hcfg, pcfg, rng):
        self.rng, self.h, self.p = rng, hcfg, pcfg
        self.lag = rng.integers(hcfg.lag_min, hcfg.lag_max + 1, n)
        self.speed = rng.integers(hcfg.speed_min, hcfg.speed_max + 1, n)
        self.noise = rng.normal(0, hcfg.noise_max / 2, n)
        self.buf = np.zeros((n, hcfg.lag_max + 1), dtype=np.int64)
        self.n = n

    def new_rally(self, mask):
        k = int(mask.sum())
        if k:
            self.noise[mask] = self.rng.normal(0, self.h.noise_max / 2, k)

    def update(self, arena):
        p = self.p
        ball_cy = (arena.y >> p.pos_frac) + p.ball_size // 2
        self.buf = np.roll(self.buf, 1, axis=1)
        self.buf[:, 0] = ball_cy
        seen = self.buf[np.arange(self.n), self.lag]
        coming = arena.vx < 0
        center = p.field_h // 2
        target_c = np.where(coming, seen + self.noise.astype(np.int64), center)
        target = target_c - p.paddle_h // 2
        move = np.clip((target - arena.hu_y) >> 2, -self.speed, self.speed)
        hu = arena.hu_y + move
        return np.clip(hu, 1, p.field_h - 1 - p.paddle_h)
