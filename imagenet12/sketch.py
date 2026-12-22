"""Deformable four-part templates with sparse oriented filter weights."""

import itertools
import math

import numpy as np
import torch
import torch.nn.functional as F

ANGLES = 8
EDGE = 16
CHANNELS = 28
PATCH = 4
PATCH_DIM = PATCH * PATCH * CHANNELS


def gabor_bank(device):
    y, x = np.mgrid[-8:9, -8:9].astype(np.float64)
    filters = []
    for wavelength in (6.0, 11.0):
        sigma = 0.40 * wavelength
        for i in range(ANGLES):
            theta = i * np.pi / ANGLES
            u = x * np.cos(theta) + y * np.sin(theta)
            v = -x * np.sin(theta) + y * np.cos(theta)
            envelope = np.exp(-0.5 * ((u / sigma) ** 2 + (v / (1.6 * sigma)) ** 2))
            for wave in (np.cos(2 * np.pi * u / wavelength), np.sin(2 * np.pi * u / wavelength)):
                a = envelope * wave
                a -= a.mean()
                filters.append(a / np.linalg.norm(a))
    return torch.tensor(np.stack(filters)[:, None], dtype=torch.float32, device=device)


def geometry(device):
    loc = np.zeros((4, 19, 9), np.int64)
    levels = []
    start = 0
    r = 0
    shifts = tuple(itertools.product((-1, 0, 1), repeat=2))
    for level, (side, origins) in enumerate(((8, (0,)), (12, (0, 2, 4)), (16, (0, 4, 8)))):
        for oy, ox in itertools.product(origins, repeat=2):
            levels.append(level)
            for q in range(4):
                yy = oy + 4 * (q // 2)
                xx = ox + 4 * (q % 2)
                for j, (dy, dx) in enumerate(shifts):
                    y = np.clip(yy + dy, 0, side - PATCH)
                    x = np.clip(xx + dx, 0, side - PATCH)
                    loc[q, r, j] = start + y * (side - PATCH + 1) + x
            r += 1
        start += (side - PATCH + 1) ** 2
    if start != 275 or r != 19:
        raise ValueError("Incorrect template placement lattice")
    return {
        "loc": torch.tensor(loc, device=device),
        "movement": torch.tensor(
            [0.08 * (abs(y) + abs(x)) for y, x in shifts], dtype=torch.float32, device=device
        ),
        "scale": torch.tensor(levels, dtype=torch.float32, device=device) * 0.04,
    }


def observations(packets, device, filters):
    packets = torch.as_tensor(packets, device=device)
    if packets.ndim != 4 or packets.shape[1:] != (192, 192, 4):
        raise ValueError("Expected the 192-square RGB and observed-pixel packet")
    rgb = F.interpolate(
        packets[..., :3].permute(0, 3, 1, 2).float() / 255.0,
        size=(128, 128),
        mode="bilinear",
        align_corners=False,
    )
    cover = F.avg_pool2d(packets[..., 3].float()[:, None], 12, stride=12)
    coefficients = rgb.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    gray = (rgb * coefficients).sum(1, keepdim=True)
    response = F.conv2d(F.pad(gray, (8, 8, 8, 8), mode="replicate"), filters, stride=4)
    energy = response.reshape(len(rgb), 2, ANGLES, 2, 32, 32).square().sum(3).add_(1.0e-10).sqrt_()
    local = F.avg_pool2d(F.pad(energy.mean(2), (2, 2, 2, 2), mode="replicate"), 5, stride=1)
    strength = torch.log1p(energy / (0.02 + local[:, :, None]))
    tilted = torch.maximum(strength.roll(1, 2), strength.roll(-1, 2)) - 0.12
    edge = F.max_pool2d(torch.maximum(strength, tilted).flatten(1, 2), 2)
    r, g, b = F.avg_pool2d(rgb, 8).unbind(1)
    u = r - (g + b) * 0.5
    v = math.sqrt(0.75) * (g - b)
    mag = (u.square() + v.square()).sqrt()
    hue = []
    for j in range(8):
        angle = j * np.pi / 4
        cosine = (math.cos(angle) * u + math.sin(angle) * v) / mag.clamp_min(1.0e-5)
        hue.append(cosine.clamp(0, 1).pow(4) * mag.clamp_max(1.0))
    lumin = 0.299 * r + 0.587 * g + 0.114 * b
    neutral = [
        (1 - (lumin - level).abs() * 3).clamp_min(0) * (1 - mag.clamp_max(1.0))
        for level in (0.0, 1 / 3, 2 / 3, 1.0)
    ]
    return torch.cat((edge, torch.stack(hue + neutral, 1)), 1), cover


def power_norm(x):
    value = x.sign() * ((x.abs() + 1.0e-4).sqrt() - 0.01)
    return F.normalize(value, p=2, dim=1, eps=1.0e-9)


def leaf_feature(raw, cover):
    pieces = []
    for size in (1, 2, 4):
        mass = F.adaptive_avg_pool2d(cover, size)
        mean = F.adaptive_avg_pool2d(raw * cover, size) / mass.clamp_min(1.0e-8)
        second = F.adaptive_avg_pool2d(raw.square() * cover, size) / mass.clamp_min(1.0e-8)
        spread = ((second - mean.square()).clamp_min(0) + 1.0e-5).sqrt() - math.sqrt(1.0e-5)
        pieces.extend(((mean * mass).flatten(1), (spread * mass).flatten(1)))
    return power_norm(torch.cat(pieces, 1))


def normalized(raw, cover, stats):
    z = ((raw - stats["mean"]) * stats["scale"]).clamp(-5.0, 5.0)
    avg = (z * cover).sum((2, 3), keepdim=True) / cover.sum((2, 3), keepdim=True).clamp_min(1.0e-6)
    return z - 0.75 * avg


def patch_bank(z, cover):
    fields = []
    support = []
    for side in (8, 12, 16):
        a = F.adaptive_avg_pool2d(z * cover, side)
        m = F.adaptive_avg_pool2d(cover, side)
        blocks = a.unfold(2, PATCH, 1).unfold(3, PATCH, 1)
        fields.append(blocks.permute(0, 2, 3, 4, 5, 1).reshape(len(z), -1, PATCH_DIM))
        support.append(F.avg_pool2d(m, PATCH, stride=1).flatten(1))
    return torch.cat(fields, 1), torch.cat(support, 1)


def root_prior(support, geom):
    anchors = geom["loc"][:, :, 4].T
    return -0.15 * (1 - support[:, anchors].mean(2)) - geom["scale"]


def possible_part(scores, support, geom, q):
    loc = geom["loc"][q]
    value = scores[:, loc] - 0.30 * (1 - support[:, loc, None])
    return value - geom["movement"][None, None, :, None]


def unpack(records, device):
    v = torch.as_tensor(records["weights"], device=device, dtype=torch.float32)
    ix = torch.as_tensor(records["indices"], device=device, dtype=torch.int64)
    if (
        ix.shape != v.shape
        or ix.shape[-2:] != (4, 8)
        or (ix < 0).any()
        or (ix >= PATCH_DIM).any()
        or not torch.isfinite(v).all()
    ):
        raise ValueError("Invalid sparse part parameters")
    if (ix.sort(-1).values.diff(dim=-1) == 0).any():
        raise ValueError("Repeated sparse part atom")
    return v.new_zeros((*v.shape[:-1], PATCH_DIM)).scatter_(-1, ix, v)


def template_matrix(t):
    return t.reshape(-1, PATCH_DIM).T.contiguous()


class Sketch:
    def __init__(self, cp, folder):
        self.filters = gabor_bank("cpu")
        self.geometry = geometry("cpu")
        stats = cp.arrays(folder + "normalization.npz")
        self.stats = {k: torch.from_numpy(stats[k]) for k in ("mean", "scale")}
        self.bank = template_matrix(unpack(cp.arrays(folder + "final-sketch.npz"), "cpu"))
        head = cp.arrays(folder + "deep-head.npz")
        self.w, self.b = (
            torch.as_tensor(head[k], dtype=torch.double) for k in ("weights", "bias")
        )

    def score(self, packets):
        z = describe(packets, self.filters, self.geometry, self.stats, self.bank)
        return (z.double() @ self.w + self.b).numpy()[0]


def describe(packets, filters, geometry, stats, bank):
    raw, cover = observations(packets, bank.device, filters)
    leaf = leaf_feature(raw, cover)
    patches, support = patch_bank(normalized(raw, cover, stats), cover)
    values = (patches @ bank).reshape(len(raw), patches.shape[1], -1, 4)
    prior = root_prior(support, geometry)
    totals = prior[:, :, None].expand(len(raw), 19, values.size(2)).clone()
    for part in range(4):
        scores = possible_part(values[:, :, :, part], support, geometry, part)
        totals.add_(scores.amax(2), alpha=0.25)
    parts = torch.cat((power_norm(totals.amax(1)), power_norm(totals.mean(1))), 1)
    z = torch.cat((leaf, parts), 1)
    return z
