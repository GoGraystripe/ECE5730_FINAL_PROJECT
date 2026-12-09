"""The MoE exactly as it would be deployed.

    Pico A:  obs -> trunk -> h (32 floats) -> aux head (y_u, time to arrival)
             router(mirror-symmetric features) -> top-1 of 3 experts
    Expert Pico (one per expert): [h, paddle] -> one hidden layer (width W) -> 32 floats
    Pico A:  head([h + expert_out, paddle]) -> 5 moves

The trunk never sees the AI paddle (that caused the "target = where my
paddle is" shortcut). A move policy can't choose up vs down without
knowing where the paddle is, so the paddle enters once, after the trunk:
as one extra input to the expert and the head, and inside the router's
"distance from paddle to target" feature.

Router features never include raw ball height, so a ball near the top and
its mirror image near the bottom are routed the same way:
  A (urgency): time to arrival, |folded arrival - paddle|, toward/away,
               closeness to contact
  B (bounce):  |y_u - center| (how far the straight-line path ends off-center,
               i.e. how many wall bounces), toward/away
  C: A + B
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

ROUTER_FEATS = {"A": 4, "B": 2, "C": 5}


def fold(y, lo, hi):
    """Reflect an unbounded height into [lo, hi] (what the walls do)."""
    L = hi - lo
    z = torch.remainder(y - lo, 2 * L)
    return lo + torch.where(z <= L, z, 2 * L - z)


class SplitMoE(nn.Module):
    def __init__(self, in_dim, field_h, ball_size, aim_frames, trunk=(64,), h_dim=32,
                 n_experts=3, expert_width=4, router="C", router_hidden=8,
                 router_noise=0.0, n_moves=5):
        super().__init__()
        layers, d = [], in_dim
        for w in list(trunk) + [h_dim]:
            layers += [nn.Linear(d, w), nn.ReLU()]
            d = w
        self.trunk = nn.Sequential(*layers)
        self.aux = nn.Linear(h_dim, 2)
        self.router_kind = router
        self.router = nn.Sequential(nn.Linear(ROUTER_FEATS[router], router_hidden), nn.ReLU(),
                                    nn.Linear(router_hidden, n_experts))
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(h_dim + 1, expert_width), nn.ReLU(),
                          nn.Linear(expert_width, h_dim))
            for _ in range(n_experts))
        self.head = nn.Linear(h_dim + 1, n_moves)
        self.n_experts, self.router_noise = n_experts, router_noise
        self.field_h, self.ball_size, self.aim_frames = field_h, ball_size, aim_frames

    def router_features(self, aux, paddle, obs):
        H = self.field_h
        y_u = aux[:, 0] * H + H / 2                      # straight-line arrival, px
        t = aux[:, 1].clamp(0, 5)                        # time to arrival / 120 frames
        toward = (obs[:, 2] > 0).float()                 # current ball vx > 0
        lo, hi = 1 + self.ball_size / 2, H - 1 - self.ball_size / 2
        dist = (fold(y_u, lo, hi) - paddle * H).abs() / H
        close = torch.exp(-t * 120 / self.aim_frames)
        off = aux[:, 0].abs()                            # |y_u - center| / H
        cols = {"A": [t, dist, toward, close], "B": [off, toward],
                "C": [t, dist, toward, close, off]}[self.router_kind]
        return torch.stack(cols, dim=1)

    def forward(self, obs, paddle, force=None, drop=None):
        """force: expert index per sample (hysteresis decides it outside).
        drop: experts that are unreachable (cable pulled)."""
        h = self.trunk(obs)
        aux = self.aux(h)
        logits = self.router(self.router_features(aux.detach(), paddle, obs))
        if self.training and self.router_noise > 0:
            logits = logits + torch.randn_like(logits) * self.router_noise
        if drop:
            m = torch.zeros(self.n_experts, dtype=torch.bool)
            m[list(drop)] = True
            logits = logits.masked_fill(m, float("-inf"))
        probs = F.softmax(logits, dim=-1)
        idx = probs.argmax(-1) if force is None else force
        p_sel = probs.gather(1, idx[:, None])[:, 0]
        gate = p_sel / p_sel.detach()                    # value 1, gradient to router
        e_in = torch.cat([h, paddle[:, None]], dim=1)
        outs = torch.stack([e(e_in) for e in self.experts], dim=1)
        e_out = outs.gather(1, idx[:, None, None].expand(-1, 1, outs.shape[-1]))[:, 0]
        moves = self.head(torch.cat([h + gate[:, None] * e_out, paddle[:, None]], dim=1))
        return moves, dict(aux=aux, probs=probs, idx=idx, router_logits=logits)

    def sizes(self):
        count = lambda m: sum(p.numel() for p in m.parameters())
        a = count(self.trunk) + count(self.aux) + count(self.router) + count(self.head)
        e = count(self.experts[0])
        h = self.head.in_features - 1
        return dict(pico_a_params=a, pico_a_bytes=4 * a, expert_params=e,
                    expert_bytes=4 * e, to_expert_bytes=4 * (h + 1), from_expert_bytes=4 * h)
