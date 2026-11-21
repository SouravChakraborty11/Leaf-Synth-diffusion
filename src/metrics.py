"""FID / KID helper shared by evaluate-style scripts (real statistics are computed once)."""
import time

import torch


class QualityMeter:
    def __init__(self, real_uint8, dev, feature=2048, kid_subset=100, n_gen=300):
        from torchmetrics.image.fid import FrechetInceptionDistance
        from torchmetrics.image.kid import KernelInceptionDistance
        self.dev = dev
        self.fid = FrechetInceptionDistance(feature=feature, reset_real_features=False).to(dev)
        self.kid = KernelInceptionDistance(feature=feature, reset_real_features=False,
                                           subset_size=min(kid_subset, n_gen, len(real_uint8))).to(dev)
        for i in range(0, len(real_uint8), 100):
            b = real_uint8[i:i + 100].to(dev)
            self.fid.update(b, real=True)
            self.kid.update(b, real=True)

    def score(self, imgs_uint8):
        self.fid.reset(); self.kid.reset()      # real statistics are kept
        for i in range(0, len(imgs_uint8), 100):
            c = imgs_uint8[i:i + 100].to(self.dev)
            self.fid.update(c, real=False)
            self.kid.update(c, real=False)
        km, ks = self.kid.compute()
        return {"fid": self.fid.compute().item(), "kid_mean": km.item(), "kid_std": ks.item()}


def diversity(imgs_uint8, labels, n_classes):
    """Mean per-pixel std (0-255 scale) within each class: a cheap intra-class diversity proxy."""
    vals = []
    for c in range(n_classes):
        x = imgs_uint8[labels == c].float()
        if len(x) > 1:
            vals.append(x.std(0).mean().item())
    return sum(vals) / max(len(vals), 1)


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def generate(bundle, labels, sampler, steps, batch, seed, guidance=1.0, eta=0.0, clip=True, dev="cuda"):
    """Generate uint8 images for `labels`; returns (images, wall seconds)."""
    from .diffusion import to_uint8
    g = torch.Generator(device=dev).manual_seed(seed)
    outs = []
    sync(dev); t0 = time.perf_counter()
    for i in range(0, len(labels), batch):
        y = labels[i:i + batch].to(dev)
        x = bundle.diffusion.sample(bundle.model, y, bundle.img_size, sampler, steps, eta=eta,
                                    guidance=guidance, clip=clip, generator=g)
        outs.append(to_uint8(x).cpu())
    sync(dev)
    return torch.cat(outs), time.perf_counter() - t0
