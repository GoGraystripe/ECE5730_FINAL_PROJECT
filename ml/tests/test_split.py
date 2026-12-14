import numpy as np
import torch

from pongml.split.config import SplitConfig
from pongml.split.env import Arena, AimingTeacher, ROLES
from pongml.split.evaluate import ari, nmi
from pongml.split.model import fold
from pongml.split.train import build_model, hysteresis_pick, play


def test_teacher_never_misses_and_labels_valid():
    sc = SplitConfig(games=64, frames=900)
    data, st = play(sc, None, seed=3)
    assert st["ai_hits"] > 100
    assert st["ai_miss_rate"] == 0.0
    lab = data["labels"].reshape(-1, 5)
    assert lab[:, 0].max() < len(ROLES)
    coming = lab[:, 3] == 1
    assert (lab[coming, 1] <= 3).all() and (lab[~coming, 1] == 4).all()
    # bounce count per crossing is no longer constant within a rally
    assert st["bounce_count_change_rate"] > 0.2


def test_model_input_has_no_ai_paddle():
    sc = SplitConfig()
    a = Arena(4, sc, np.random.default_rng(0))
    o1 = a.obs().copy()
    a.ai_q[:] = a.ai_q + (50 << 5)
    assert np.array_equal(o1, a.obs())


def test_router_mirror_symmetric():
    """Flipping the ball vertically (and the paddle) doesn't change routing."""
    sc = SplitConfig()
    m = build_model(sc).eval()
    torch.manual_seed(0)
    obs = torch.rand(64, 4 * sc.history + 1)
    pad = torch.rand(64)
    aux = torch.randn(64, 2) * 0.5
    f1 = m.router_features(aux, pad, obs)
    aux_m = aux.clone(); aux_m[:, 0] = -aux[:, 0]
    f2 = m.router_features(aux_m, 1 - pad, obs)
    # paddle flip in 0..1 center coords: 1 - pad mirrors around the middle
    assert torch.allclose(f1, f2, atol=1e-5)


def test_fold():
    y = torch.tensor([10.0, 100.0, 480.0, -50.0, 1000.0])
    z = fold(y, 7.0, 473.0)
    assert (z >= 7).all() and (z <= 473).all()
    assert z[1] == 100.0


def test_hysteresis():
    probs = torch.tensor([[0.5, 0.45, 0.05], [0.2, 0.75, 0.05]])
    cur = torch.tensor([1, 0])
    out = hysteresis_pick(probs, cur, 0.1)
    assert out.tolist() == [1, 1]       # 0.05 gain: stay; 0.55 gain: switch


def test_nmi_ari():
    a = np.array([0, 0, 1, 1, 2, 2] * 50)
    b = (a + 1) % 3                      # same split, different numbering
    assert abs(nmi(a, b) - 1) < 1e-9 and abs(ari(a, b) - 1) < 1e-9
    c = np.random.default_rng(0).integers(0, 3, len(a))
    assert nmi(a, c) < 0.05 and abs(ari(a, c)) < 0.05
