"""Noise schedules for diffusion models (linear and cosine).

All schedules return a dict of 1-D float64 tensors of length T that the
`Diffusion` class turns into the quantities it needs.
"""
import math

import torch


def linear_betas(T: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02):
    """Ho et al. 2020 linear schedule."""
    return torch.linspace(beta_start, beta_end, T, dtype=torch.float64)


def cosine_betas(T: int = 1000, s: float = 0.008, max_beta: float = 0.999):
    """Nichol & Dhariwal 2021 cosine schedule.

    alpha_bar(t) = f(t) / f(0),  f(t) = cos^2( (t/T + s) / (1 + s) * pi / 2 )
    beta_t = 1 - alpha_bar(t) / alpha_bar(t-1), clipped to max_beta.
    """
    def f(t):
        return math.cos((t / T + s) / (1 + s) * math.pi / 2) ** 2

    betas = [min(1 - f(i + 1) / f(i), max_beta) for i in range(T)]
    return torch.tensor(betas, dtype=torch.float64)


def make_betas(name: str, T: int = 1000, cosine_s: float = 0.008):
    if name == "linear":
        return linear_betas(T)
    if name == "cosine":
        return cosine_betas(T, s=cosine_s)
    raise ValueError(f"Unknown schedule '{name}' (use 'linear' or 'cosine')")


def make_schedule(name: str, T: int = 1000, cosine_s: float = 0.008):
    """Return every pre-computed array used by the samplers / training loss."""
    betas = make_betas(name, T, cosine_s)
    alphas = 1.0 - betas
    ab = torch.cumprod(alphas, dim=0)
    ab_prev = torch.cat([torch.ones(1, dtype=torch.float64), ab[:-1]])
    post_var = betas * (1.0 - ab_prev) / (1.0 - ab)
    return {
        "betas": betas,
        "alphas": alphas,
        "alphas_cumprod": ab,
        "alphas_cumprod_prev": ab_prev,
        "sqrt_ab": ab.sqrt(),
        "sqrt_1m_ab": (1 - ab).sqrt(),
        "sqrt_recip_ab": (1.0 / ab).sqrt(),
        "sqrt_recipm1_ab": (1.0 / ab - 1).sqrt(),
        "post_var": post_var,
        "post_logvar": torch.log(torch.cat([post_var[1:2], post_var[1:]])),
        "post_coef1": betas * ab_prev.sqrt() / (1 - ab),
        "post_coef2": (1 - ab_prev) * alphas.sqrt() / (1 - ab),
    }
