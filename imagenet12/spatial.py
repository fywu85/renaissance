"""Spatial match kernels fit to local gradients, binary pattern histograms and colour."""

from io import BytesIO

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

SIDE, CELL, LEVELS = 24, 8, 4
BINS = (1, 2, 3)


def raw_cells(blob):
    """Pack RGB and an observed cell mask. Incomplete border cells replicate the last pixel."""
    with Image.open(BytesIO(blob)) as image:
        image = image.convert("RGB")
        w, h = image.size
        scale = (SIDE * CELL) / max(w, h)
        w, h = max(1, round(w * scale)), max(1, round(h * scale))
        rgb = np.asarray(image.resize((w, h), Image.Resampling.BILINEAR))
    size = SIDE * CELL
    cols, rows = (w + CELL - 1) // CELL, (h + CELL - 1) // CELL
    x, y = (SIDE - cols) // 2 * CELL, (SIDE - rows) // 2 * CELL
    out = np.empty((size, size, 4), np.uint8)
    out[..., :3] = np.pad(rgb, ((y, size - h - y), (x, size - w - x), (0, 0)), mode="edge")
    out[..., 3] = 0
    out[y : y + rows * CELL, x : x + cols * CELL, 3] = 1
    return out


def tables(device):
    uniform = np.full(256, 58, np.uint8)
    uniform_ids = [v for v in range(256) if (v ^ (((v << 1) & 255) | (v >> 7))).bit_count() <= 2]
    if len(uniform_ids) != 58:
        raise ArithmeticError("Expected 58 oriented uniform patterns")
    uniform[uniform_ids] = np.arange(58, dtype=np.uint8)
    dy, dx = np.mgrid[-255:256, -255:256]
    direction = np.mod(np.arctan2(dy, dx), 2 * np.pi) * (18 / (2 * np.pi))
    left = np.floor(direction).astype(np.int32)
    strength = np.hypot(dx, dy) * 256
    upper = np.rint(strength * (direction - left)).astype(np.int32)
    votes = np.stack((left % 18, np.rint(strength).astype(np.int32) - upper, upper), -1)
    return torch.as_tensor(uniform, device=device), torch.as_tensor(
        votes.reshape(-1, 3), device=device
    )


def groups(x):
    n, h, w = x.shape[:3]
    return (
        x.reshape(n, h // CELL, CELL, w // CELL, CELL, *x.shape[3:])
        .transpose(2, 3)
        .reshape(n, h // CELL, w // CELL, CELL * CELL, *x.shape[3:])
    )


def histogram(indices, width, weights=None):
    count = torch.zeros((*indices.shape[:-1], width), dtype=torch.int32, device=indices.device)
    if weights is None:
        weights = torch.ones_like(indices, dtype=torch.int32)
    return count.scatter_add_(-1, indices.long(), weights)


def hellinger(hist):
    z = hist.float()
    return (z / z.sum(-1, keepdim=True).clamp_min(1)).sqrt()


def stem(packets, device, lookups):
    rgb = torch.as_tensor(packets, device=device)
    mask = rgb[:, ::CELL, ::CELL, 3].bool()
    rgb = rgb[..., :3].int()
    gray = (77 * rgb[..., 0] + 150 * rgb[..., 1] + 29 * rgb[..., 2] + 128) // 256
    n, h, w = gray.shape
    pad = F.pad(gray[:, None], (3, 3, 3, 3), mode="replicate")[:, 0]

    def shifted(dy, dx):
        return pad[:, 3 + dy : 3 + dy + h, 3 + dx : 3 + dx + w]

    dx, dy = shifted(0, 1) - shifted(0, -1), shifted(1, 0) - shifted(-1, 0)
    vote = lookups[1][((dy + 255) * 511 + dx + 255).long()]
    idx, low, high = (groups(z) for z in vote.unbind(-1))
    ang = histogram(idx, 18, low) + histogram((idx + 1) % 18, 18, high)
    blocks = [hellinger(ang)]
    for r in (1, 3):
        code = torch.zeros_like(gray)
        for bit, (oy, ox) in enumerate(
            ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))
        ):
            code |= (shifted(r * oy, r * ox) >= gray).int() << bit
        blocks.append(hellinger(histogram(groups(lookups[0][code.long()]), 59)))
    colors = groups(rgb).float() / 255
    mean = colors.mean(-2)
    sd = (colors - mean.unsqueeze(-2)).square().mean(-2).sqrt()
    x = torch.cat((*blocks, mean, sd), -1) * mask[..., None]
    return x, mask


def position_basis():
    axis = np.linspace(-1, 1, 4)
    xy = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    anchors = np.array([(y, x) for y in (-0.67, 0.67) for x in (-0.67, 0.67)])

    def kernel(x, y):
        return np.exp(-((x[:, None] - y) ** 2).sum(-1) / 0.8)

    eig, u = np.linalg.eigh(kernel(anchors, anchors))
    return (kernel(xy, anchors) @ (u * eig**-0.5) @ u.T).copy()


def distance(x, c):
    return (x.square().sum(-1, keepdim=True) + c.square().sum(-1) - 2 * (x @ c.T)).clamp_min_(0)


def appearance(x, p):
    x = (x.double() - p["mean"]) * p["scale"]
    return (-distance(x, p["centers"]) / p["bandwidth"]).exp() @ p["whitener"]


def neighborhood(z, mask, basis):
    n = len(z)
    phi = basis.expand(n, -1, -1)
    windows = (
        F.pad((z * mask[..., None]).permute(0, 3, 1, 2), (1, 1, 1, 1))
        .unfold(2, 4, 2)
        .unfold(3, 4, 2)
    )
    count = F.avg_pool2d(mask[:, None].float(), 4, 2, 1, divisor_override=1)[:, 0]
    out = torch.einsum("bchwij,bijp->bhwpc", windows, phi.reshape(n, 4, 4, -1)).flatten(-2)
    out = out / count.clamp_min(1)[..., None]
    out = F.normalize(out, dim=-1, eps=1e-12)
    return out.float(), count > 0


def pool(z, mask):
    n, h, w, d = z.shape
    blocks = []
    for bins in BINS:

        def region(iy, ix):
            ys = slice(iy * h // bins, (iy + 1) * h // bins)
            xs = slice(ix * w // bins, (ix + 1) * w // bins)
            weight = mask[:, ys, xs, None].double()
            part = z[:, ys, xs] * weight
            number = weight.sum((1, 2)).clamp_min(1)
            return torch.cat(
                (part.sum((1, 2)) / number, (part.square().sum((1, 2)) / number).sqrt()), -1
            )

        blocks.append(
            torch.cat([region(y, x) for y in range(bins) for x in range(bins)], -1) / bins
        )
    return torch.cat(blocks, -1)


def unpack(arrays, device):
    return [
        {
            k: torch.as_tensor(arrays[f"{level}_{k}"], dtype=torch.float64, device=device)
            for k in ("mean", "scale", "centers", "bandwidth", "whitener")
        }
        for level in range(LEVELS)
    ]


class Spatial:
    def __init__(self, cp, folder):
        self.lookup = tables("cpu")
        self.basis = torch.as_tensor(position_basis())
        self.maps = unpack(cp.arrays(folder + "aligned-maps.npz"), "cpu")
        head = cp.arrays(folder + "joint.npz")
        self.w, self.b = (
            torch.as_tensor(head[k], dtype=torch.double) for k in ("weights", "bias")
        )

    def score(self, packets):
        f = describe(packets, self.lookup, self.maps, self.basis)
        return (f @ self.w + self.b).numpy()[0]


def describe(packets, lookup, maps, basis):
    x, mask = stem(packets, basis.device, lookup)
    levels = []
    for level in range(LEVELS):
        z = appearance(x, maps[level])
        levels.append(pool(z, mask))
        if level + 1 < LEVELS:
            x, mask = neighborhood(z, mask, basis)
    f = torch.cat(levels, dim=-1)
    return f
