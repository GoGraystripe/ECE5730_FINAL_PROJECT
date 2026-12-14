"""Settings for the role-vs-bounce split experiments.

Physics is fixed (no condition schedule): 1280 px field, AI paddle on the
right, paddle hit angle on both paddles.
"""
from dataclasses import dataclass, field, asdict

from ..config import PhysicsConfig, HumanConfig


def split_physics(**kw):
    # The field is twice pong_test's width, so the ball is faster than in
    # pong_test (about 2 s per crossing instead of 5-7 s). Without this the
    # slow paddle speed always has time and "emergency" never happens.
    base = dict(hit_angle="replace", min_vx=8192, max_vx=12288,
                min_hit_vx=8192, max_speed=32768)
    base.update(kw)
    return PhysicsConfig(**base)


def pico_physics(**kw):
    """Spencer's two-board game (pi4/pong_ethernet.c, main @ 53405c5):
    10 px ball (MAX_OFFSET 44), serve vx +-3 / vy +-1 px/frame at the center
    of the screen that missed, speed cap 12 px/frame per component, no
    minimum |vx| after a paddle hit, UDP handover at the seam, miss at the
    outer wall limit, paddle face counted inclusively."""
    base = dict(ball_size=10, hit_angle="replace", min_vx=6144, max_vx=6144,
                max_vy=2048, min_hit_vx=0, max_speed=24576, screens=True,
                face_inclusive=True, edge_out=True, serve="screen")
    base.update(kw)
    return PhysicsConfig(**base)


def split_human():
    # better than the old scripted human, so rallies last long enough for
    # the ball to speed up (fast balls are what force "emergency" moves)
    return HumanConfig(lag_min=1, lag_max=6, speed_min=6, speed_max=12)


@dataclass
class SplitConfig:
    name: str = "split"
    seed: int = 0
    physics: PhysicsConfig = field(default_factory=split_physics)
    human: HumanConfig = field(default_factory=split_human)
    human_aim_max: int = 35      # px: scripted human aims at offsets in +-this
    human_aim_noise: float = 8.0 # px of extra aim noise

    # AI paddle moves (Q.5 px/frame): fast up, slow up, stay, slow down, fast down
    fast: int = 192              # 6 px/frame
    slow: int = 48               # 1.5 px/frame

    # teacher + labels
    aim_frames: int = 30         # "aim" = approaching and within this many frames of contact
    aim_candidates: int = 9      # contact offsets the teacher tries
    aim_span: int = 40           # px: candidates spread over +-this

    history: int = 4             # frames of ball history in the trunk input

    # model, exactly as it would be deployed
    trunk: tuple = (64,)         # hidden layers before h
    h_dim: int = 32
    n_experts: int = 3
    expert_width: int = 4        # one hidden layer
    router: str = "C"            # "A" urgency, "B" |y_u - center|, "C" both
    router_hidden: int = 8
    router_noise: float = 0.3
    hysteresis: float = 0.1      # eval/deploy: switch only if new expert's prob is this much higher

    # losses
    aux_coef: float = 1.0        # trunk predicts straight-line arrival height and time
    lb_coef: float = 0.05        # load balancing (moderate)
    switch_coef: float = 0.05    # router change between consecutive frames
    sharp_coef: float = 0.01     # router entropy (sharpness)
    guide_label: str = ""        # "role" or "bounce": fading MI nudge (guided runs only)
    guide_coef: float = 0.0
    guide_fade_epochs: int = 8

    # data + training
    games: int = 768
    frames: int = 900
    rounds: int = 4              # round 0 copies the teacher, then DAgger
    epochs_per_round: int = 5
    batch: int = 4096
    lr: float = 3e-3

    def to_dict(self):
        return asdict(self)
