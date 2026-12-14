"""Every tunable setting in one place.

The physics is NOT agreed yet, so every physics choice is a field here.
Change a default (or pass a different config) instead of editing the code.
Units follow pong_test.c: positions are Q.5 (1/32 px), velocities Q.11
(1/2048 px/frame). They are stored in 64-bit numpy ints here; the Pico
side would need 32-bit, because a 1280 px field overflows fix11_5.
"""
from dataclasses import dataclass, field, asdict


@dataclass
class PhysicsConfig:
    pos_frac: int = 5
    vel_frac: int = 11

    field_w: int = 1280          # both monitors side by side
    field_h: int = 480
    ball_size: int = 12

    # spawn speed (raw Q.11), same as pong_test
    min_vx: int = 4096
    max_vx: int = 8192
    max_vy: int = 6144

    # every bounce multiplies velocity by speedup_num / speedup_den
    speedup_num: int = 17
    speedup_den: int = 16
    max_speed: int = 24576       # 12 px/frame
    wall_speedup: bool = True    # pong_test speeds up on walls too

    paddle_h: int = 80
    paddle_w: int = 6
    paddle_x: int = 10           # gap between screen edge and paddle
    right_side: str = "paddle"   # "paddle" = AI paddle, "wall" = pong_test
    ai_paddle_speed: int = 6     # px/frame the AI paddle moves per action

    # "bumper" condition: a block in the middle of the field
    bumper_w: int = 24
    bumper_h: int = 120
    bumper_kick: int = 48        # vy added per px of off-center hit (raw Q.11)

    # paddle hit angle (both paddles). "none" = pong_test (paddle only flips
    # vx); "replace" = outgoing vy set by contact offset; "add" = offset
    # term added to incoming vy. Max 45 degrees at the paddle edge.
    hit_angle: str = "none"
    min_hit_vx: int = 4096       # |vx| after a paddle hit is at least 2 px/frame

    # optional extras, off by default
    fixed_bumper: bool = False   # bumper block always at the seam (x = 640)
    ai_momentum: bool = False    # AI paddle is acceleration-limited
    ai_accel: int = 16           # Q.5 px/frame^2 when ai_momentum is on

    # "wind" condition can't slow |vx| below this (raw Q.11), so the
    # ball never stalls or turns around in mid-air
    min_vx_floor: int = 1024

    # --- two-board Pico details (pi4/pong_ethernet.c), off by default ---
    # screens: the field is two screens of field_w/2. A ball whose top-left
    #   x passes the left screen's X_MAX (w/2 - ball) going right is handed
    #   over and appears at the right screen's x = 0 (full x = w/2); going
    #   left past full x = w/2 it appears at the left screen's X_MAX.
    screens: bool = False
    # face_inclusive: paddle crossing counts when the ball lands exactly on
    #   the face (<= / >= in the C instead of < / >)
    face_inclusive: bool = False
    # edge_out: a miss is when the ball's top-left passes the outer wall
    #   limit (x < 1 on the left, x > w - 1 - ball on the right), not when it
    #   has fully left the field
    edge_out: bool = False
    # serve: "range" = pong_test (field center, |vx| in [min_vx, max_vx],
    #   vy in [-max_vy, max_vy]); "screen" = pong_ethernet spawnBall(): at the
    #   center (w/4 or 3w/4, h/2) of the screen that missed, vx = +-min_vx,
    #   vy = +-max_vy, signs random
    serve: str = "range"


# Condition parameters (all raw fixed point):
#   g: added to vy every frame (gravity)
#   w: added to vx every frame (wind, negative = blows toward the human)
#   c: vy += (c * vx) >> vel_frac every frame (curve depends on direction)
#   s: speed scale in 1/16 (16 = normal speed)
#   b: 1 = bumper block present
CONDITION_LIBRARY = {
    "normal":  dict(g=0,   w=0,  c=0,  s=16, b=0),
    "gravity": dict(g=120, w=0,  c=0,  s=16, b=0),
    "wind":    dict(g=0,   w=-6, c=0,  s=16, b=0),
    "curve":   dict(g=0,   w=0,  c=24, s=16, b=0),
    "fast":    dict(g=0,   w=0,  c=0,  s=24, b=0),
    "bumper":  dict(g=0,   w=0,  c=0,  s=16, b=1),
}


@dataclass
class ScheduleConfig:
    conditions: list = field(default_factory=lambda: list(CONDITION_LIBRARY))
    phase_min: int = 600         # frames a condition lasts (60 fps)
    phase_max: int = 1500
    ramp_prob: float = 0.5       # chance a change is gradual
    ramp_min: int = 120
    ramp_max: int = 360


@dataclass
class HumanConfig:
    """Scripted stand-in for the human (only used to generate rallies)."""
    lag_min: int = 2             # frames of reaction delay
    lag_max: int = 10
    noise_max: float = 25.0      # px of aim error, resampled every rally
    speed_min: int = 5           # px/frame paddle speed limit
    speed_max: int = 10


@dataclass
class RunConfig:
    name: str = "default"
    seed: int = 0
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    human: HumanConfig = field(default_factory=HumanConfig)

    told: bool = False           # True: the condition is given as input
    history: int = 4             # frames of ball history in the input

    # model output: "target" = where the paddle should go (a simple
    # deadband controller on Pico A moves it there), "action" = up/stay/down
    output: str = "target"

    # model
    n_experts: int = 3
    expert_hidden: int = 128
    trunk: tuple = (128, 64)
    top_k: int = 1
    router_noise: float = 0.3    # noise on router logits while training

    # losses
    # target-mode loss weight: errors matter most when the ball is coming
    # and close. weight = 1 + near_weight * x (x = 0..1 across the field)
    # while approaching, receding_weight while moving away.
    near_weight: float = 3.0
    receding_weight: float = 0.3
    lb_coef: float = 0.01        # load-balancing loss (Switch Transformer)
    nudge_coef: float = 0.0      # >0: fading push toward condition-aligned routing
    nudge_fade_epochs: int = 6

    # data + training
    games: int = 1024
    frames: int = 900
    rounds: int = 4              # round 0 copies the teacher, then DAgger
    epochs_per_round: int = 5
    batch: int = 4096
    lr: float = 3e-3

    def to_dict(self):
        return asdict(self)
