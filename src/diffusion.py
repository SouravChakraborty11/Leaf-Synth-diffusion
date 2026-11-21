"""Gaussian diffusion: training loss, DDPM ancestral sampler, DDIM sampler, CFG.

Images live in [-1, 1]. The network predicts the noise epsilon.
Guidance convention:  eps = eps_uncond + w * (eps_cond - eps_uncond)
(w = 1 -> plain conditional model, w > 1 -> stronger class adherence).
"""
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .schedules import make_schedule
from .unet import UNet


def _extract(a, t, shape):
    return a[t].float().reshape(-1, *([1] * (len(shape) - 1)))


class Diffusion:
    def __init__(self, schedule="cosine", T=1000, device="cpu", cosine_s=0.008):
        self.schedule, self.T = schedule, T
        self.device = torch.device(device)
        self.s = {k: v.to(self.device) for k, v in make_schedule(schedule, T, cosine_s).items()}

    # ---------------------------------------------------------------- training
    def q_sample(self, x0, t, noise):
        return _extract(self.s["sqrt_ab"], t, x0.shape) * x0 + \
            _extract(self.s["sqrt_1m_ab"], t, x0.shape) * noise

    def loss(self, model, x0, y, p_uncond=0.1):
        """Epsilon-prediction MSE with label dropout for classifier-free guidance."""
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,), device=x0.device)
        noise = torch.randn_like(x0)
        drop = torch.rand(B, device=x0.device) < p_uncond
        y = torch.where(drop, torch.full_like(y, model.num_classes), y)
        return F.mse_loss(model(self.q_sample(x0, t, noise), t, y).float(), noise)

    # ---------------------------------------------------------------- sampling
    def _eps(self, model, x, t, y, guidance, amp):
        tt = torch.full((x.shape[0],), t, device=x.device, dtype=torch.long)
        ctx = torch.autocast(self.device.type, dtype=torch.float16) \
            if (amp and self.device.type == "cuda") else nullcontext()
        with ctx:
            if guidance == 1.0:
                return model(x, tt, y).float()
            null = torch.full_like(y, model.num_classes)
            out = model(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([y, null])).float()
            ec, eu = out.chunk(2)
            return eu + guidance * (ec - eu)

    def _noise(self, shape, generator):
        return torch.randn(shape, device=self.device, generator=generator)

    @torch.no_grad()
    def ddpm_sample(self, model, y, img_size, guidance=1.0, clip=True, generator=None,
                    amp=True, callback=None):
        """Ancestral sampling with all T steps (the slow baseline)."""
        x = self._noise((y.shape[0], 3, img_size, img_size), generator)
        for n, t in enumerate(reversed(range(self.T))):
            eps = self._eps(model, x, t, y, guidance, amp)
            tt = torch.full((x.shape[0],), t, device=x.device, dtype=torch.long)
            x0 = _extract(self.s["sqrt_recip_ab"], tt, x.shape) * x - \
                _extract(self.s["sqrt_recipm1_ab"], tt, x.shape) * eps
            if clip:
                x0 = x0.clamp(-1, 1)
            mean = _extract(self.s["post_coef1"], tt, x.shape) * x0 + \
                _extract(self.s["post_coef2"], tt, x.shape) * x
            if t > 0:
                std = (0.5 * _extract(self.s["post_logvar"], tt, x.shape)).exp()
                x = mean + std * self._noise(x.shape, generator)
            else:
                x = mean
            if callback:
                callback(n + 1, self.T)
        return x.clamp(-1, 1)

    @torch.no_grad()
    def ddim_sample(self, model, y, img_size, steps=50, eta=0.0, guidance=1.0, clip=True,
                    generator=None, amp=True, callback=None):
        """DDIM (Song et al. 2021) on a uniformly spaced sub-sequence of timesteps."""
        steps = min(steps, self.T)
        taus = np.linspace(0, self.T - 1, steps).round().astype(int)[::-1]  # descending
        ab = self.s["alphas_cumprod"]
        x = self._noise((y.shape[0], 3, img_size, img_size), generator)
        for n, t in enumerate(taus):
            eps = self._eps(model, x, int(t), y, guidance, amp)
            ab_t = ab[t].float()
            ab_prev = ab[taus[n + 1]].float() if n + 1 < len(taus) else torch.tensor(1.0, device=x.device)
            x0 = (x - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()
            if clip:
                x0 = x0.clamp(-1, 1)
                eps = (x - ab_t.sqrt() * x0) / (1 - ab_t).sqrt()  # keep (x0, eps) consistent
            sigma = eta * ((1 - ab_prev) / (1 - ab_t)).sqrt() * (1 - ab_t / ab_prev).sqrt()
            dir_xt = (1 - ab_prev - sigma ** 2).clamp(min=0).sqrt() * eps
            x = ab_prev.sqrt() * x0 + dir_xt
            if eta > 0 and n + 1 < len(taus):
                x = x + sigma * self._noise(x.shape, generator)
            if callback:
                callback(n + 1, len(taus))
        return x.clamp(-1, 1)

    def sample(self, model, y, img_size, sampler="ddim", steps=50, eta=0.0, guidance=1.0,
               clip=True, generator=None, amp=True, callback=None):
        """Dispatch helper. Returns float images in [-1, 1]."""
        was_training = model.training
        model.eval()
        try:
            if sampler == "ddpm":
                return self.ddpm_sample(model, y, img_size, guidance, clip, generator, amp, callback)
            return self.ddim_sample(model, y, img_size, steps, eta, guidance, clip, generator, amp, callback)
        finally:
            model.train(was_training)


def to_uint8(x):
    """[-1,1] float (N,3,H,W) -> uint8 (N,3,H,W)."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


# -------------------------------------------------------------- checkpoints
@dataclass
class Bundle:
    model: torch.nn.Module
    diffusion: Diffusion
    classes: list
    img_size: int
    config: dict


def build_model(cfg: dict) -> UNet:
    return UNet(img_size=cfg["img_size"], num_classes=len(cfg["classes"]), **cfg["model_args"])


def load_model(path, device="cpu") -> Bundle:
    """Rebuild model + diffusion from a checkpoint (config is stored inside)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg)
    model.load_state_dict({k: v.float() for k, v in ck["ema"].items()})
    model.to(device).eval()
    diff = Diffusion(cfg["schedule"], cfg.get("T", 1000), device, cfg.get("cosine_s", 0.008))
    return Bundle(model, diff, list(cfg["classes"]), cfg["img_size"], cfg)
