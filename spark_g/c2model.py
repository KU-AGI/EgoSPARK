"""LoRA layer and small helpers shared by the SPARK-G modules (stage_g, ib_model).

LoRALinear wraps a frozen nn.Linear: y = base(x) + (x A^T) B^T * alpha / r, with A ~ N(0, 1 / in_features) and B = 0 at init
(computed in float32, cast back to the input dtype). add_lora replaces every nn.Linear child named in LORA_TARGETS."""
import math

import torch
import torch.nn as nn

LORA_TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj_qkv', 'in_proj_z', 'out_proj')


class LoRALinear(nn.Module):
    def __init__(self, base, r=16, alpha=32):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features, dtype=torch.float32) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))

    def forward(self, x):
        return self.base(x) + ((x.float() @ self.A.t()) @ self.B.t() * self.scale).to(x.dtype)


def add_lora(lm, r):
    out = []
    for name, mod in list(lm.named_modules()):
        for child, sub in list(mod.named_children()):
            if child in LORA_TARGETS and isinstance(sub, nn.Linear):
                lo = LoRALinear(sub, r).to(sub.weight.device)
                setattr(mod, child, lo)
                out.append(name + '.' + child)
    return out


def sg_mix(x, g):
    """forward value x; gradient scaled by g (g = 0: detached)"""
    return x.detach() if g == 0 else x.detach() + g * (x - x.detach())


def fourier(t, n=8):
    f = torch.arange(n, device=t.device, dtype=torch.float32)
    a = t[..., None].float() * (2 ** f) * math.pi
    return torch.cat([a.sin(), a.cos()], -1)
