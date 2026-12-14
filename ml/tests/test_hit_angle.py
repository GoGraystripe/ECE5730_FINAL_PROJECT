"""Paddle hit angle: center hit is flat, edge hit is 45 degrees, top and
bottom hits mirror each other, and the math truncates like C."""
import numpy as np
import pytest

from pongml.config import PhysicsConfig, CONDITION_LIBRARY
from pongml.physics import (Geometry, advance, apply_hit_angle, c_div, int_to_pos,
                            max_offset, predict_arrival, vel_to_pos_step)

PAD = 200


def prm(n):
    return {k: np.full(n, v, dtype=np.int64) for k, v in CONDITION_LIBRARY["normal"].items()}


def hit_at(offsets, side, mode="replace", vx_mag=8192, vy_in=0):
    """Fire balls into a paddle at the given contact offsets (px)."""
    cfg = PhysicsConfig(hit_angle=mode)
    geo = Geometry(cfg)
    off = np.asarray(offsets, dtype=np.int64)
    n = len(off)
    ball_top = PAD + cfg.paddle_h // 2 + off - cfg.ball_size // 2
    # start one move earlier so the ball is exactly at the offset on contact
    y = int_to_pos(ball_top, cfg) - vel_to_pos_step(np.int64(vy_in), cfg)
    if side == "right":
        x = np.full(n, geo.r_face - 32, dtype=np.int64)
        vx = np.full(n, vx_mag, dtype=np.int64)
    else:
        x = np.full(n, geo.l_face + 32, dtype=np.int64)
        vx = np.full(n, -vx_mag, dtype=np.int64)
    vy = np.full(n, vy_in, dtype=np.int64)
    pad = np.full(n, PAD, dtype=np.int64)
    x2, y2, vx2, vy2, ev = advance(x, y, vx, vy, prm(n), cfg, geo, hu_y=pad, ai_y=pad)
    hits = ev["right_hit"] if side == "right" else ev["left_hit"]
    assert hits.all()
    return vx2, vy2, cfg


@pytest.mark.parametrize("side", ["right", "left"])
def test_center_hit_is_flat(side):
    vx, vy, _ = hit_at([0], side, vy_in=3000)
    assert vy[0] == 0
    assert (vx[0] < 0) == (side == "right")       # ball sent back


@pytest.mark.parametrize("side", ["right", "left"])
def test_edge_hit_is_max_angle(side):
    _, _, cfg = hit_at([0], side)
    mo = max_offset(cfg)
    vx, vy, _ = hit_at([mo, -mo], side)
    assert np.all(np.abs(vy) == np.abs(vx))       # tan = 1 -> 45 degrees
    # nothing past the edge can be steeper (offsets are clamped)
    vx_in, vy_in, _ = hit_at([mo - 10, -(mo - 10)], side)
    assert np.all(np.abs(vy_in) < np.abs(vx_in))


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("mode", ["replace", "add"])
def test_top_bottom_mirror(side, mode):
    offs = np.arange(1, 46)
    vxa, vya, _ = hit_at(offs, side, mode)
    vxb, vyb, _ = hit_at(-offs, side, mode)
    assert np.array_equal(vxa, vxb)
    assert np.array_equal(vya, -vyb)


def test_c_truncation_for_negative_values():
    cfg = PhysicsConfig(hit_angle="replace")
    # offset -1 with |vx| = 4100: -4100 / 45 = -91.1 -> C gives -91 (floor would be -92)
    hit = np.array([True])
    y = int_to_pos(np.array([PAD + 40 - 1 - 6]), cfg)
    vx, vy = apply_hit_angle(hit, y, np.array([PAD]), np.array([-4100]), np.array([0]), cfg)
    assert vy[0] == -91
    assert c_div(np.array([-4100]), 45)[0] == -91


def test_min_vx_after_hit():
    cfg = PhysicsConfig(hit_angle="replace")
    hit = np.array([True])
    y = int_to_pos(np.array([PAD + 40 - 6]), cfg)
    vx, _ = apply_hit_angle(hit, y, np.array([PAD]), np.array([-1000]), np.array([0]), cfg)
    assert vx[0] == -cfg.min_hit_vx


def test_add_mode_caps_at_45():
    vx, vy, _ = hit_at([45], "right", mode="add", vy_in=20000)
    assert abs(vy[0]) <= abs(vx[0])


def test_fixed_bumper_flag():
    cfg = PhysicsConfig(fixed_bumper=True)
    geo = Geometry(cfg)
    # ball flying flat into the bumper from the left must bounce back
    x = np.array([geo.bx0 - int_to_pos(cfg.ball_size + 1, cfg)])
    y = np.array([(geo.by0 + geo.by1) // 2])
    x2, _, vx2, _, _ = advance(x, y, np.array([8192]), np.array([0]), prm(1), cfg, geo,
                               hu_y=np.array([PAD]), ai_y=np.array([PAD]))
    assert vx2[0] < 0


def test_predict_arrival_counts_bounces():
    cfg = PhysicsConfig(hit_angle="replace")
    geo = Geometry(cfg)
    x = np.array([geo.center_x] * 2)
    y = np.array([geo.center_y] * 2)
    vx = np.array([8192, 8192])
    vy = np.array([0, 8192])                    # flat: 0 bounces; 45 deg: several
    _, t, b, found = predict_arrival(x, y, vx, vy, prm(2), cfg, geo)
    assert found.all()
    assert b[0] == 0 and b[1] >= 1
