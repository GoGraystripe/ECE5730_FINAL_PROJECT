"""pico_physics() follows pi4/pong_ethernet.c (main @ 53405c5)."""
import numpy as np

from pongml.physics import Geometry, advance, max_offset, spawn
from pongml.split.config import pico_physics
from pongml.split.env import normal_params

C = pico_physics()
G = Geometry(C)
P = lambda px: np.array([px << 5], dtype=np.int64)


def step(x, y, vx, vy, hu=200, ai=200):
    return advance(P(x), P(y), np.array([vx]), np.array([vy]), normal_params(1), C, G,
                   hu_y=np.array([hu]), ai_y=np.array([ai]))


def test_max_offset_is_44():
    assert max_offset(C) == 44


def test_handover_left_to_right():
    # left screen X_MAX = 630; passing it reappears at the right screen's x = 0
    x, *_ = step(628, 100, 6144, 0)
    assert x[0] == 640 << 5


def test_handover_right_to_left():
    x, *_ = step(641, 100, -6144, 0)
    assert x[0] == 630 << 5


def test_miss_at_outer_wall_limit():
    *_, ev = step(1267, 300, 6144, 0, ai=0)          # paddle far away
    assert ev["right_out"][0]                         # 1270 > X_MAX 1269
    *_, ev = step(3, 300, -6144, 0, hu=0)
    assert ev["left_out"][0]                          # 0 < X_MIN 1


def test_serve_on_screen_that_missed():
    rng = np.random.default_rng(0)
    x, y, vx, vy = spawn(4, C, G, rng, side=np.array([0, 1, 0, 1]))
    assert list(x >> 5) == [320, 960, 320, 960] and set(y >> 5) == {240}
    assert set(np.abs(vx)) == {6144} and set(np.abs(vy)) == {2048}
