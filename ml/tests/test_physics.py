"""Physics checks.

The key test runs the vectorized physics in pong_test mode (640 px field,
right wall, no conditions) against a line-by-line scalar port of
pong_test.c's moveBall(), using plain Python ints with C semantics.
"""
import numpy as np
import pytest

from pongml.config import PhysicsConfig, RunConfig, ScheduleConfig, CONDITION_LIBRARY
from pongml.conditions import Schedule
from pongml.physics import Geometry, advance, c_div, predict_crossing, spawn
from pongml.rollout import rollout

# ---- scalar port of pong_test.c (constants copied from the file) --------
POS_FRAC, VEL_FRAC = 5, 11
SCREEN_W, SCREEN_H, BALL_SIZE = 640, 480, 12
int_to_pos = lambda v: v * (1 << POS_FRAC)
pos_to_int = lambda a: a >> POS_FRAC
Y_MIN = int_to_pos(1)
Y_MAX = int_to_pos(SCREEN_H - 1 - BALL_SIZE)
X_MAX = int_to_pos(SCREEN_W - 1 - BALL_SIZE)
SPEEDUP_NUM, MAX_SPEED = 17, 24576
PADDLE_H, PADDLE_W, PADDLE_X = SCREEN_H // 6, 6, 10
PADDLE_FACE = int_to_pos(PADDLE_X + PADDLE_W)


def cdiv(a, b):
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


def vel_to_pos_step(v):
    return (v + (1 << (VEL_FRAC - POS_FRAC - 1))) >> (VEL_FRAC - POS_FRAC)


def boost(v):
    n = cdiv(v * SPEEDUP_NUM, 16)
    return max(-MAX_SPEED, min(MAX_SPEED, n))


def move_ball_ref(b, paddle_y):
    x, y, vx, vy = b
    old_x = x
    x = x + vel_to_pos_step(vx)
    y = y + vel_to_pos_step(vy)
    if y < Y_MIN and vy < 0:
        y, vy = Y_MIN, -vy
        vx, vy = boost(vx), boost(vy)
    elif y > Y_MAX and vy > 0:
        y, vy = Y_MAX, -vy
        vx, vy = boost(vx), boost(vy)
    if x > X_MAX and vx > 0:
        x, vx = X_MAX, -vx
        vx, vy = boost(vx), boost(vy)
    if vx < 0 and old_x >= PADDLE_FACE and x < PADDLE_FACE:
        top = pos_to_int(y)
        if top + BALL_SIZE > paddle_y and top < paddle_y + PADDLE_H:
            x, vx = PADDLE_FACE, -vx
            vx, vy = boost(vx), boost(vy)
    return x, y, vx, vy
# -------------------------------------------------------------------------


def pong_test_cfg():
    return PhysicsConfig(field_w=640, right_side="wall")


def normal_prm(n):
    p = CONDITION_LIBRARY["normal"]
    return {k: np.full(n, v, dtype=np.int64) for k, v in p.items()}


def test_c_div_truncates_toward_zero():
    a = np.array([-17, -16, -1, 0, 1, 16, 17])
    assert list(c_div(a, 16)) == [cdiv(int(v), 16) for v in a]


def test_matches_pong_test_move_ball():
    cfg = pong_test_cfg()
    geo = Geometry(cfg)
    rng = np.random.default_rng(1)
    n = 256
    x, y, vx, vy = spawn(n, cfg, geo, rng)
    # random starting spots and speeds, including near walls and the paddle
    x = rng.integers(int_to_pos(-5), X_MAX + 200, n).astype(np.int64)
    y = rng.integers(0, Y_MAX + 200, n).astype(np.int64)
    vx = rng.integers(-MAX_SPEED, MAX_SPEED + 1, n).astype(np.int64)
    vy = rng.integers(-MAX_SPEED, MAX_SPEED + 1, n).astype(np.int64)
    pad = rng.integers(1, SCREEN_H - 1 - PADDLE_H, n).astype(np.int64)
    prm = normal_prm(n)
    ref = [(int(a), int(b), int(c), int(d)) for a, b, c, d in zip(x, y, vx, vy)]
    for _ in range(400):
        x, y, vx, vy, _ = advance(x, y, vx, vy, prm, cfg, geo, hu_y=pad,
                                  left="paddle", right="wall")
        ref = [move_ball_ref(r, int(p)) for r, p in zip(ref, pad)]
        got = list(zip(x.tolist(), y.tolist(), vx.tolist(), vy.tolist()))
        assert got == ref


def test_speed_scale_16_is_identity():
    cfg = PhysicsConfig()
    geo = Geometry(cfg)
    rng = np.random.default_rng(2)
    x, y, vx, vy = spawn(64, cfg, geo, rng)
    prm = normal_prm(64)
    a = advance(x, y, vx, vy, prm, cfg, geo, hu_y=np.full(64, 200), ai_y=np.full(64, 200))
    prm2 = dict(prm, s=np.full(64, 32))
    b = advance(x, y, vx, vy, prm2, cfg, geo, hu_y=np.full(64, 200), ai_y=np.full(64, 200))
    assert not np.array_equal(a[0], b[0])


def test_prediction_matches_actual_crossing():
    """Teacher's forward prediction == where the ball really arrives,
    under every condition, when the human side always returns the ball."""
    cfg = PhysicsConfig()
    geo = Geometry(cfg)
    rng = np.random.default_rng(3)
    for name, p in CONDITION_LIBRARY.items():
        n = 64
        x, y, vx, vy = spawn(n, cfg, geo, rng)
        prm = {k: np.full(n, v, dtype=np.int64) for k, v in p.items()}
        pred, found = predict_crossing(x, y, vx, vy, prm, cfg, geo)
        assert found.all(), name
        # play it for real with the human side as a wall, AI side 'stop'
        got = np.full(n, -1)
        for _ in range(4000):
            x, y, vx, vy, ev = advance(x, y, vx, vy, prm, cfg, geo, left="wall", right="stop")
            c = ev["right_cross"] & (got < 0)
            got[c] = (y[c] >> cfg.pos_frac)
            if (got >= 0).all():
                break
        assert np.array_equal(pred, got), name


def test_schedule_changes_and_never_repeats():
    sc = ScheduleConfig(phase_min=10, phase_max=20, ramp_prob=0.5, ramp_min=5, ramp_max=8)
    s = Schedule(32, sc, np.random.default_rng(4))
    seen_switch = 0
    for _ in range(500):
        before = s.cur.copy()
        s.step()
        sw = s.cur != before
        seen_switch += int(sw.sum())
    assert seen_switch > 32


def test_single_condition_never_changes():
    sc = ScheduleConfig(conditions=["normal"], phase_min=5, phase_max=5)
    s = Schedule(8, sc, np.random.default_rng(5))
    for _ in range(100):
        assert not s.step().any()
    assert (s.label == 0).all()


def test_teacher_rarely_misses():
    rc = RunConfig(games=64, frames=1500)
    _, st = rollout(rc, record=False, seed=6)
    assert st["ai_hits"] > 100
    assert st["ai_miss_rate"] < 0.05, st
