"""Ball physics for many games at once, in integer fixed point.

The normal-condition path follows pong_test.c's moveBall() step for step
(same rounding, same C-style division, same bounce order), extended with:
  - an AI paddle on the right (mirror of the human paddle check)
  - condition forces (gravity, wind, curve, speed scale, bumper block)
All arrays are int64 numpy arrays with one entry per game.
"""
import numpy as np

from .config import PhysicsConfig


def c_div(a, d):
    """C integer division (truncates toward zero) for a positive divisor."""
    return np.where(a >= 0, a // d, -((-a) // d))


def int_to_pos(px, cfg: PhysicsConfig):
    return np.int64(px) << cfg.pos_frac


def pos_to_int(p, cfg: PhysicsConfig):
    return p >> cfg.pos_frac


def vel_to_pos_step(v, cfg: PhysicsConfig):
    sh = cfg.vel_frac - cfg.pos_frac
    return (v + (1 << (sh - 1))) >> sh


def boost(v, cfg: PhysicsConfig):
    n = c_div(v * cfg.speedup_num, cfg.speedup_den)
    return np.clip(n, -cfg.max_speed, cfg.max_speed)


class Geometry:
    """Precomputed limits in Q.5 position units."""

    def __init__(self, cfg: PhysicsConfig):
        B = cfg.ball_size
        self.y_min = int_to_pos(1, cfg)
        self.y_max = int_to_pos(cfg.field_h - 1 - B, cfg)
        self.x_max = int_to_pos(cfg.field_w - 1 - B, cfg)
        # x of the ball's top-left corner when it touches a paddle face
        self.l_face = int_to_pos(cfg.paddle_x + cfg.paddle_w, cfg)
        self.r_face = int_to_pos(cfg.field_w - cfg.paddle_x - cfg.paddle_w - B, cfg)
        self.l_out = int_to_pos(-B, cfg)
        self.r_out = int_to_pos(cfg.field_w, cfg)
        bx0 = (cfg.field_w - cfg.bumper_w) // 2
        by0 = (cfg.field_h - cfg.bumper_h) // 2
        self.bx0 = int_to_pos(bx0, cfg)
        self.bx1 = int_to_pos(bx0 + cfg.bumper_w, cfg)
        self.by0 = int_to_pos(by0, cfg)
        self.by1 = int_to_pos(by0 + cfg.bumper_h, cfg)
        self.center_x = int_to_pos((cfg.field_w - B) // 2, cfg)
        half = cfg.field_w // 2
        self.seam = int_to_pos(half, cfg)               # right screen's x = 0
        self.seam_l = int_to_pos(half - B, cfg)         # left screen's X_MAX
        self.edge_l = int_to_pos(1, cfg)                # left screen's X_MIN
        self.serve_x = (int_to_pos(half // 2, cfg), int_to_pos(half + half // 2, cfg))
        self.serve_y = int_to_pos(cfg.field_h // 2, cfg)
        self.center_y = int_to_pos((cfg.field_h - B) // 2, cfg)


def _overlap(y, pad_top, cfg):
    ball_top = pos_to_int(y, cfg)
    return (ball_top + cfg.ball_size > pad_top) & (ball_top < pad_top + cfg.paddle_h)


def _speed_up(m, vx, vy, cfg):
    return np.where(m, boost(vx, cfg), vx), np.where(m, boost(vy, cfg), vy)


def max_offset(cfg: PhysicsConfig):
    """Largest contact offset (px) that still counts as a hit: 45 by default."""
    return cfg.paddle_h // 2 + cfg.ball_size // 2 - 1


def contact_offset(y, pad_top, cfg: PhysicsConfig):
    """Ball center minus paddle center, in whole px (y is Q.5 ball top)."""
    return (pos_to_int(y, cfg) + cfg.ball_size // 2) - (pad_top + cfg.paddle_h // 2)


def apply_hit_angle(hit, y, pad_top, vx, vy, cfg: PhysicsConfig):
    """Paddle hit angle, applied after the paddle flips vx and before the
    speed-up. tan(angle) = offset / max_offset, so an edge hit leaves at
    45 degrees and a center hit leaves flat (vy = 0).
      "replace": outgoing vy comes only from the offset
      "add":     offset term is added to the incoming vy, capped at 45 deg
    |vx| is raised to at least min_hit_vx. All integer, C-style division.
    """
    if cfg.hit_angle == "none":
        return vx, vy
    mo = max_offset(cfg)
    off = np.clip(contact_offset(y, pad_top, cfg), -mo, mo)
    avx = np.maximum(np.abs(vx), cfg.min_hit_vx)
    new_vx = np.where(vx >= 0, avx, -avx)
    turn = c_div(avx * off, mo)
    if cfg.hit_angle == "replace":
        new_vy = turn
    elif cfg.hit_angle == "add":
        new_vy = np.clip(vy + turn, -avx, avx)
    else:
        raise ValueError(cfg.hit_angle)
    return np.where(hit, new_vx, vx), np.where(hit, new_vy, vy)


def advance(x, y, vx, vy, prm, cfg: PhysicsConfig, geo: Geometry,
            hu_y=None, ai_y=None, left="paddle", right="paddle"):
    """Move every ball one frame. Returns new (x, y, vx, vy) and event masks.

    prm: dict of per-game arrays g, w, c, s, b (see config.CONDITION_LIBRARY)
    left:  "paddle" (human paddle at hu_y), "wall" (always bounces, flat),
           or "stop" (prediction mode: report when the ball reaches the face)
    right: "paddle" (AI paddle at ai_y), "wall" (pong_test), or
           "stop" (prediction mode: report when the ball reaches the face)
    """
    old_x, old_y = x, y

    # --- condition forces (all zero under "normal") -------------------
    vy = vy + prm["g"]
    vy = vy + ((prm["c"] * vx) >> cfg.vel_frac)
    sgn = np.where(vx >= 0, 1, -1)
    vx_w = (vx + prm["w"]) * sgn                      # speed along travel dir
    vx = np.where(prm["w"] != 0, sgn * np.maximum(vx_w, cfg.min_vx_floor), vx)
    vx = np.clip(vx, -cfg.max_speed, cfg.max_speed)
    vy = np.clip(vy, -cfg.max_speed, cfg.max_speed)

    # --- move (pong_test: x += vel_to_pos_step(vx)), scaled by s/16 ----
    x = x + ((vel_to_pos_step(vx, cfg) * prm["s"]) >> 4)
    y = y + ((vel_to_pos_step(vy, cfg) * prm["s"]) >> 4)

    ws = cfg.wall_speedup
    # --- top and bottom walls ------------------------------------------
    m = (y < geo.y_min) & (vy < 0)
    wall = m
    y = np.where(m, geo.y_min, y)
    vy = np.where(m, -vy, vy)
    if ws:
        vx, vy = _speed_up(m, vx, vy, cfg)
    m = (y > geo.y_max) & (vy > 0)
    wall = wall | m
    y = np.where(m, geo.y_max, y)
    vy = np.where(m, -vy, vy)
    if ws:
        vx, vy = _speed_up(m, vx, vy, cfg)

    # --- bumper block (a condition, or always there with fixed_bumper) --
    bump = (prm["b"] != 0) | bool(cfg.fixed_bumper)
    if bump.any():
        B = int_to_pos(cfg.ball_size, cfg)
        inside = bump & (x + B > geo.bx0) & (x < geo.bx1) & (y + B > geo.by0) & (y < geo.by1)
        from_l = inside & (old_x + B <= geo.bx0)
        from_r = inside & ~from_l & (old_x >= geo.bx1)
        from_t = inside & ~from_l & ~from_r & (old_y + B <= geo.by0)
        from_b = inside & ~from_l & ~from_r & ~from_t & (old_y >= geo.by1)
        stuck = inside & ~from_l & ~from_r & ~from_t & ~from_b
        x = np.where(from_l, geo.bx0 - B, x)
        vx = np.where(from_l, -np.abs(vx), vx)
        x = np.where(from_r, geo.bx1, x)
        vx = np.where(from_r, np.abs(vx), vx)
        y = np.where(from_t, geo.by0 - B, y)
        vy = np.where(from_t, -np.abs(vy), vy)
        y = np.where(from_b, geo.by1, y)
        vy = np.where(from_b, np.abs(vy), vy)
        # spawned/overlapping inside: push out the way it is travelling
        x = np.where(stuck & (vx > 0), geo.bx1, np.where(stuck, geo.bx0 - B, x))
        # side hits get an angle kick from where they hit (like a round
        # bumper); otherwise a flat ball loops between bumper and paddle
        side = from_l | from_r
        off = ((y + B // 2) - (geo.by0 + geo.by1) // 2) >> cfg.pos_frac   # px
        kick = off * cfg.bumper_kick
        kick = np.where(np.abs(off) < 4, np.where(vy >= 0, 1, -1) * cfg.bumper_kick * 4, kick)
        vy = np.where(side, vy + kick, vy)
        hit = from_l | from_r | from_t | from_b
        if ws:
            vx, vy = _speed_up(hit, vx, vy, cfg)

    ev = {"wall": wall}
    inc = cfg.face_inclusive
    # --- right side ----------------------------------------------------
    if right == "wall":
        m = (x > geo.x_max) & (vx > 0)
        x = np.where(m, geo.x_max, x)
        vx = np.where(m, -vx, vx)
        vx, vy = _speed_up(m, vx, vy, cfg)
        ev["right_hit"] = m
    else:
        past = (x >= geo.r_face) if inc else (x > geo.r_face)
        cross = (vx > 0) & (old_x <= geo.r_face) & past
        if right == "stop":
            ev["right_cross"] = cross
        else:
            hit = cross & _overlap(y, ai_y, cfg)
            x = np.where(hit, geo.r_face, x)
            vx = np.where(hit, -vx, vx)
            vx, vy = apply_hit_angle(hit, y, ai_y, vx, vy, cfg)
            vx, vy = _speed_up(hit, vx, vy, cfg)
            ev["right_hit"] = hit
            ev["right_out"] = (x > geo.x_max) & (vx > 0) if cfg.edge_out else x > geo.r_out

    # --- left side (pong_test's paddle check) ---------------------------
    past = (x <= geo.l_face) if inc else (x < geo.l_face)
    cross = (vx < 0) & (old_x >= geo.l_face) & past
    if left == "stop":
        ev["left_cross"] = cross
        ev["left_hit"] = np.zeros_like(cross)
        ev["left_out"] = np.zeros_like(cross)
        x = _handover(old_x, x, vx, cfg, geo)
        return x, y, vx, vy, ev
    hit = cross if left == "wall" else cross & _overlap(y, hu_y, cfg)
    x = np.where(hit, geo.l_face, x)
    vx = np.where(hit, -vx, vx)
    if left == "paddle":
        vx, vy = apply_hit_angle(hit, y, hu_y, vx, vy, cfg)
    vx, vy = _speed_up(hit, vx, vy, cfg)
    ev["left_hit"] = hit
    ev["left_out"] = (x < geo.edge_l) & (vx < 0) if cfg.edge_out else x < geo.l_out
    x = _handover(old_x, x, vx, cfg, geo)
    return x, y, vx, vy, ev


def _handover(old_x, x, vx, cfg, geo):
    """Two screens: the ball jumps across the seam like the UDP handover
    (the C checks this after the paddles, in the same frame).
    Left screen -> right: top-left x passes X_MAX = w/2 - ball, reappears at w/2.
    Right screen -> left: x goes below w/2, reappears at w/2 - ball."""
    if not cfg.screens:
        return x
    right = (vx > 0) & (old_x <= geo.seam_l) & (x > geo.seam_l)
    left = (vx < 0) & (old_x >= geo.seam) & (x < geo.seam)
    return np.where(right, geo.seam, np.where(left, geo.seam_l, x))


def spawn(n, cfg: PhysicsConfig, geo: Geometry, rng: np.random.Generator, side=None):
    """pong_test spawnBall(): center, |vx| in [MIN_VX, MAX_VX], random sign.
    serve="screen": pong_ethernet spawnBall() on the screen that missed
    (side: 0 = left, 1 = right, None = random)."""
    if cfg.serve == "screen":
        if side is None:
            side = rng.integers(0, 2, n)
        x = np.where(np.asarray(side) == 1, geo.serve_x[1], geo.serve_x[0]).astype(np.int64)
        y = np.full(n, geo.serve_y, dtype=np.int64)
        vx = np.where(rng.integers(0, 2, n) == 1, cfg.min_vx, -cfg.min_vx).astype(np.int64)
        vy = np.where(rng.integers(0, 2, n) == 1, cfg.max_vy, -cfg.max_vy).astype(np.int64)
        return x, y, vx, vy
    x = np.full(n, geo.center_x, dtype=np.int64)
    y = np.full(n, geo.center_y, dtype=np.int64)
    vx = rng.integers(cfg.min_vx, cfg.max_vx + 1, n).astype(np.int64)
    vx = np.where(rng.integers(0, 2, n) == 1, -vx, vx)
    vy = rng.integers(-cfg.max_vy, cfg.max_vy + 1, n).astype(np.int64)
    return x, y, vx, vy


def predict_arrival(x, y, vx, vy, prm, cfg: PhysicsConfig, geo: Geometry,
                    side="right", horizon=3000, return_state=False):
    """Simulate forward until each ball reaches a paddle face.

    side="right": stop at the AI face, the human side is a flat wall.
    side="left":  stop at the human face, the AI side is a flat wall.
    Returns (y_px of ball top at the face, frames until then,
             top/bottom wall bounces on the way, found), plus the ball's
             (vx, vy) at that moment if return_state.
    """
    n = len(x)
    out_y = np.full(n, pos_to_int(geo.center_y, cfg), dtype=np.int64)
    out_t = np.full(n, horizon, dtype=np.int64)
    out_b = np.zeros(n, dtype=np.int64)
    found = np.zeros(n, dtype=bool)
    out_vx = np.zeros(n, dtype=np.int64)
    out_vy = np.zeros(n, dtype=np.int64)
    if side == "right":
        keep = ~((x > geo.r_face) & (vx > 0))      # already past: never crosses
    else:
        keep = ~((x < geo.l_face) & (vx < 0))
    idx = np.arange(n)[keep]
    x, y, vx, vy = x[keep], y[keep], vx[keep], vy[keep]
    p = {k: v[keep] for k, v in prm.items()}
    bounces = np.zeros(len(idx), dtype=np.int64)
    left, right = ("wall", "stop") if side == "right" else ("stop", "wall")
    key = "right_cross" if side == "right" else "left_cross"
    for t in range(1, horizon + 1):
        if len(idx) == 0:
            break
        x, y, vx, vy, ev = advance(x, y, vx, vy, p, cfg, geo, left=left, right=right)
        bounces += ev["wall"]
        c = ev[key]
        if c.any():
            out_y[idx[c]] = pos_to_int(y[c], cfg)
            out_t[idx[c]] = t
            out_b[idx[c]] = bounces[c]
            out_vx[idx[c]] = vx[c]
            out_vy[idx[c]] = vy[c]
            found[idx[c]] = True
            keep = ~c
            idx, x, y, vx, vy, bounces = idx[keep], x[keep], y[keep], vx[keep], vy[keep], bounces[keep]
            p = {k: v[keep] for k, v in p.items()}
    if return_state:
        return out_y, out_t, out_b, found, out_vx, out_vy
    return out_y, out_t, out_b, found


def predict_crossing(x, y, vx, vy, prm, cfg: PhysicsConfig, geo: Geometry,
                     horizon=3000):
    """Where (ball top y, px) will each ball reach the AI paddle face?
    Human side treated as a flat wall. Returns (y_px, found)."""
    y_px, _, _, found = predict_arrival(x, y, vx, vy, prm, cfg, geo, "right", horizon)
    return y_px, found
