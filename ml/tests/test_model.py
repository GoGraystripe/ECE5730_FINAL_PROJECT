import numpy as np
import torch

from pongml.config import RunConfig
from pongml.model import MoEPolicy, load_balance_loss, routing_mutual_info
from pongml.rollout import Arena, obs_dim


def test_top1_output_is_exactly_one_expert():
    torch.manual_seed(0)
    m = MoEPolicy(10, n_experts=3, top_k=1, n_out=1).eval()
    x = torch.randn(32, 10)
    out, aux = m(x)
    h = m.trunk(x)
    for i in range(32):
        e = int(aux["top_idx"][i, 0])
        want = m.head(h[i] + m.experts[e](h[i]))
        assert torch.allclose(out[i], want, atol=1e-6)


def test_top1_router_gets_gradient():
    m = MoEPolicy(10, n_experts=3, top_k=1, n_out=1)
    out, _ = m(torch.randn(64, 10))
    out.sum().backward()
    assert m.router.weight.grad.abs().sum() > 0


def test_dropped_expert_never_chosen():
    m = MoEPolicy(10, n_experts=3, top_k=2, n_out=1).eval()
    _, aux = m(torch.randn(256, 10), drop=[1])
    assert not (aux["top_idx"] == 1).any()


def test_obs_dims_match():
    for told in (False, True):
        for output in ("target", "action"):
            rc = RunConfig(told=told, output=output)
            a = Arena(4, rc, np.random.default_rng(0))
            assert a.obs().shape == (4, obs_dim(rc))


def test_aux_losses():
    probs = torch.full((100, 4), 0.25)
    top = torch.arange(100).remainder(4).unsqueeze(1)
    assert abs(load_balance_loss(probs, top, 4).item() - 1.0) < 1e-6
    # routing fully determined by condition -> MI = log(4)
    cond = torch.arange(100).remainder(4)
    onehot = torch.nn.functional.one_hot(cond, 4).float()
    assert abs(routing_mutual_info(onehot, cond, 4).item() - np.log(4)) < 1e-3
