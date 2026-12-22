"""Scattering Fisher coefficients and the two-stage convolutional recursive feature machine."""

from io import BytesIO

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import fft

from detectors import PANEL

SIDE, PAD, ORIENTATIONS = 96, 16, 6
SCALES = (4, 8, 16, 32)
REGIONS = 16
SITES, PCA_DIM = 121, 64


def filters():
    freq = fft.fftfreq(SIDE + 2 * PAD)
    x, y = np.meshgrid(freq, freq)
    radius = np.hypot(x, y)
    angle = np.arctan2(y, x)
    radius[0, 0] = 1
    response = []
    for theta in np.arange(ORIENTATIONS) * np.pi / ORIENTATIONS:
        delta = np.angle(np.exp(1j * (angle - theta)))
        angular = np.exp(-0.5 * (delta / (np.pi / 9)) ** 2) * (np.abs(delta) < np.pi / 2)
        bank = [angular * np.exp(-0.5 * (np.log(radius * w) / 0.5) ** 2) for w in SCALES]
        response.append(np.stack(bank))
    bank = np.stack(response).astype(np.float32)
    bank[:, :, 0, 0] = 0
    bank.setflags(write=False)
    return bank


def luminance(blob):
    with Image.open(BytesIO(blob)) as img:
        gray = img.convert("L")
        factor = SIDE / max(gray.size)
        size = tuple(max(1, round(d * factor)) for d in gray.size)
        val = np.asarray(gray.resize(size, Image.Resampling.BILINEAR), dtype=np.float32) / 255
    h, w = val.shape
    top = (SIDE - h) // 2
    left = (SIDE - w) // 2
    return np.pad(val, ((top, SIDE - h - top), (left, SIDE - w - left)), mode="reflect")


def coordinates():
    iy, ix = np.mgrid[:11, :11]
    return np.ascontiguousarray(
        np.column_stack((ix.ravel() + 1, iy.ravel() + 1)) / 12 - 0.5, np.float32
    )


def cells(maps):
    """Average 8 by 8 pixel cells and keep the full filter order."""
    return maps.reshape(len(maps), -1, 12, 8, 12, 8).mean((3, 5)).permute(0, 2, 3, 1)


class Wavelets:
    def __init__(self, device):
        self.device = device
        self.filters = torch.tensor(filters().copy(), device=device)

    def tables(self, pixels):
        x = torch.as_tensor(pixels, dtype=torch.float32, device=self.device)
        d = PAD
        spectrum = torch.fft.fft2(F.pad(x[:, None], (d,) * 4, mode="reflect")[:, 0])
        amplitude = torch.fft.ifft2(spectrum[:, None, None] * self.filters)[..., d:-d, d:-d].abs()
        second = []
        for s in range(3):
            envelope = torch.fft.fft2(F.pad(amplitude[:, :, s], (d,) * 4, mode="reflect"))
            for t in range(s + 1, 4):
                response = torch.fft.ifft2(envelope[:, :, None] * self.filters[None, None, :, t])
                second.append(cells(response[..., d:-d, d:-d].abs()))
        return cells(amplitude), torch.cat(second, dim=-1)

    def packets(self, blobs):
        tables = self.tables(np.stack([luminance(b) for b in blobs]))
        parts = []
        for v in tables:
            joined = torch.cat(
                (v[:, :-1, :-1], v[:, :-1, 1:], v[:, 1:, :-1], v[:, 1:, 1:]), dim=-1
            )
            windows = joined.reshape(len(blobs), SITES, -1)
            parts.append((windows / windows.sum(dim=-1, keepdim=True).clamp_min(1e-20)).sqrt())
        return torch.cat(parts, dim=-1) * (2**-0.5)


class Pool:
    def __init__(self, dictionary, device):
        self.device = device
        self.mean, self.var, self.prior = (
            torch.as_tensor(dictionary[k], dtype=torch.float64, device=device)
            for k in ("means", "variances", "priors")
        )
        inv = self.var.reciprocal()
        self.inv = inv.T.contiguous()
        self.linear = (self.mean * inv).T.contiguous()
        self.offset = self.prior.clamp_min(1e-300).log() - 0.5 * (
            self.var.log() + self.mean.square() * inv
        ).sum(1)
        self.offset[self.prior < 1.0e-6] = -torch.inf
        self.xy = torch.as_tensor(coordinates(), device=device, dtype=torch.float64)
        self.scale = self.prior.clamp_min(1e-30).rsqrt()

    def __call__(self, projected):
        z = torch.as_tensor(projected, device=self.device, dtype=torch.float64)
        if z.ndim != 3 or z.shape[1:] != (SITES, PCA_DIM):
            raise ValueError("Wrong scattering site bank shape")
        x = torch.cat((z, self.xy.expand(len(z), -1, -1)), dim=-1)
        sq = x.square()
        post = torch.softmax(x @ self.linear - 0.5 * (sq @ self.inv) + self.offset, dim=-1)
        post.masked_fill_(post < 1.0e-6, 0.0)
        mass = post.sum(1)[:, :, None]
        first = post.transpose(1, 2) @ x
        second = (
            post.transpose(1, 2) @ sq - 2 * self.mean * first + mass * self.mean.square()
        ) / self.var - mass
        a = (first - mass * self.mean) * self.var.rsqrt()
        v = torch.stack((a, second * (2**-0.5)), dim=1) * (self.scale / SITES)[None, None, :, None]
        signed = (v.sign() * v.abs().sqrt()).flatten(1)
        return (signed / signed.norm(dim=1, keepdim=True).clamp_min(1e-12)).float()


def pixels(blob):
    with Image.open(BytesIO(blob)) as src:
        rgb = src.convert("RGB")
    w, h = rgb.size
    scale = SIDE / max(w, h)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    if rgb.size != (width, height):
        rgb = rgb.resize((width, height), Image.Resampling.LANCZOS)
    left, top = (SIDE - width) // 2, (SIDE - height) // 2
    b = np.array([top, left, top + height, left + width], np.int16)
    return np.pad(
        np.asarray(rgb),
        ((top, SIDE - height - top), (left, SIDE - width - left), (0, 0)),
        mode="edge",
    ), b


def scale(width):
    return np.sqrt(2.0 / width) / 4.0


def patch_grid(im, bounds, embedding):
    """Return B by 16 spatial cells by sites by patch coordinates, with a validity mask."""
    rgb = im.permute(0, 3, 1, 2).float().mul_(2 / 255.0).sub_(1.0)
    b = bounds.long()
    axis = torch.arange(0, SIDE, 3, device=rgb.device)

    # Nearest grid cell for exotic one-pixel letterboxed images still has a valid center.
    def axis_mask(lo, hi):
        mask = (axis[None] >= lo[:, None]) & (axis[None] < hi[:, None])
        fallback = (axis[None] - (lo + hi - 1)[:, None] * 0.5).abs().argmin(1)
        return mask | ((~mask.any(1))[:, None] & F.one_hot(fallback, len(axis)).bool())

    mask = axis_mask(b[:, 0], b[:, 2])[:, :, None] & axis_mask(b[:, 1], b[:, 3])[:, None, :]
    padded = F.pad(rgb, (2, 2, 2, 2), mode="replicate")
    if embedding is None:
        cols = F.unfold(padded, 5, stride=3)
    else:
        activations = F.relu(F.conv2d(padded, embedding.reshape(-1, 3, 5, 5), stride=3)) * np.sqrt(
            2.0
        )
        valid = mask[:, None].to(activations.dtype)
        count = F.avg_pool2d(valid, 2)
        grid = F.avg_pool2d(activations * valid, 2) / count.clamp_min(0.25)
        mask = count[:, 0] > 0
        cols = F.unfold(F.pad(grid, (1, 1, 1, 1), mode="replicate"), 3)
    n, dim, _ = cols.shape
    side = mask.shape[-1]
    block = side // 4
    sites = (
        cols.reshape(n, dim, 4, block, 4, block)
        .permute(0, 2, 4, 3, 5, 1)
        .reshape(n, REGIONS, block * block, dim)
    )
    valid = (
        mask.reshape(n, 4, block, 4, block)
        .permute(0, 1, 3, 2, 4)
        .reshape(n, REGIONS, block * block)
    )
    return sites, valid


def representation(patches, valid, kernel):
    z = F.relu(patches @ kernel.T)
    z = (z * valid[..., None]).sum(2) / valid.sum(2).clamp_min(1)[..., None]
    return (scale(len(kernel)) * z).flatten(1)


class Texture:
    def __init__(self, cp):
        self.wave = Wavelets("cpu")
        d = cp.arrays(PANEL + "scatter/dictionary.npz")
        self.pool = Pool(d, "cpu")
        self.center, self.basis = (
            torch.as_tensor(d[k], dtype=torch.double) for k in ("center", "basis")
        )
        op = cp.arrays(PANEL + "convrfm/deep.npz")
        self.embedding, self.kernel, self.coef, self.bias = (
            torch.from_numpy(op[k]) for k in ("embedding", "kernel", "coef", "bias")
        )

    def scatter(self, blob):
        z = self.wave.packets([blob])
        return self.pool(((z.double() - self.center) @ self.basis).float()).numpy()[0]

    def rfm(self, blob):
        """Two fitted patch maps, masked spatial averages and a fixed linear readout."""
        rgb, bounds = pixels(blob)
        sites, valid = patch_grid(
            torch.from_numpy(rgb[None]), torch.from_numpy(bounds[None]), self.embedding
        )
        return (representation(sites, valid, self.kernel) @ self.coef + self.bias)[0].numpy()
