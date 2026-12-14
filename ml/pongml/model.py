"""Mixture-of-experts policy.

    obs -> trunk -> h (32 numbers) -> router -> top-k experts -> combine -> head
    head = paddle target (1 number) or up/stay/down scores (3)

On the hardware: Pico A runs trunk + router + head; h is what goes over
Ethernet to the chosen expert Pico(s), and each expert sends back its
32-number output. With top-1 the combine step is just "use the reply".

Gating: gate values are the top-k router probabilities renormalized to sum
to 1 (so top-1 means gate = 1, nothing to compute on the Pico). For top-1
a straight-through factor p / p.detach() keeps the value at 1 but still
lets the task loss train the router, as in the Switch Transformer.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MoEPolicy(nn.Module):
    def __init__(self, in_dim, n_experts=3, expert_hidden=48, trunk=(64, 32),
                 top_k=1, router_noise=0.0, n_out=3):
        super().__init__()
        layers, d = [], in_dim
        for w in trunk:
            layers += [nn.Linear(d, w), nn.ReLU()]
            d = w
        self.trunk = nn.Sequential(*layers)
        self.h_dim = d
        self.router = nn.Linear(d, n_experts)
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(d, expert_hidden), nn.ReLU(), nn.Linear(expert_hidden, d))
            for _ in range(n_experts))
        self.head = nn.Linear(d, n_out)
        self.n_experts, self.top_k, self.router_noise = n_experts, top_k, router_noise

    def forward(self, x, k=None, drop=None):
        """drop: list of expert indices that are unreachable (cable pulled)."""
        k = min(k or self.top_k, self.n_experts)
        h = self.trunk(x)
        logits = self.router(h)
        if self.training and self.router_noise > 0:
            logits = logits + torch.randn_like(logits) * self.router_noise
        if drop:
            mask = torch.zeros(self.n_experts, dtype=torch.bool)
            mask[list(drop)] = True
            logits = logits.masked_fill(mask, float("-inf"))
            k = min(k, self.n_experts - len(drop))
        probs = F.softmax(logits, dim=-1)
        topv, topi = probs.topk(k, dim=-1)
        gates = topv / topv.sum(-1, keepdim=True)
        if k == 1:
            gates = topv / topv.detach()
        # experts are tiny, so compute all of them and pick (same result)
        outs = torch.stack([e(h) for e in self.experts], dim=1)        # B,E,d
        chosen = outs.gather(1, topi.unsqueeze(-1).expand(-1, -1, outs.shape[-1]))
        moe = (gates.unsqueeze(-1) * chosen).sum(1)
        logits_out = self.head(h + moe)
        return logits_out, dict(router_logits=logits, probs=probs, top_idx=topi)

    def sizes(self):
        """Parameter counts and float32 bytes, per part (for the Pico budget)."""
        count = lambda m: sum(p.numel() for p in m.parameters())
        e = count(self.experts[0])
        a = count(self.trunk) + count(self.router) + count(self.head)
        return dict(pico_a_params=a, pico_a_bytes=4 * a,
                    expert_params=e, expert_bytes=4 * e,
                    total_params=count(self), message_bytes=4 * self.h_dim)


def load_balance_loss(probs, top_idx, n_experts):
    """Switch Transformer: n * sum_i (fraction routed to i) * (mean prob of i)."""
    f = F.one_hot(top_idx[:, 0], n_experts).float().mean(0)
    p = probs.mean(0)
    return n_experts * (f * p).sum()


def routing_mutual_info(probs, cond, n_cond):
    """I(expert; condition) estimated from soft router probabilities.
    Higher = the condition predicts which expert is used."""
    eps = 1e-8
    one = F.one_hot(cond, n_cond).float()                 # B,C
    counts = one.sum(0)                                   # C
    p_e_c = (one.T @ probs) / (counts[:, None] + eps)     # C,E
    pi_c = counts / counts.sum()
    p_e = probs.mean(0)
    h_e = -(p_e * (p_e + eps).log()).sum()
    h_e_c = -(pi_c[:, None] * p_e_c * (p_e_c + eps).log()).sum()
    return h_e - h_e_c
