"""Final multinomial classifier. All coordinates are functions of just one query and training data."""

import numpy as np

FIELDS = "VPCAMJ"
TERMS = (
    "detail",
    "inside",
    "match",
    "coarse",
    "selected",
    "P",
    "J",
    "outside",
    "C",
    "A",
    "M",
    *(k + "k" for k in FIELDS),
    *("zV1_" + k for k in FIELDS),
    *("background_" + k for k in FIELDS),
)


def center(x):
    diff = x - x[0]
    return diff - diff.mean(axis=0)


def evidence(v, hundred, matches, patch, support, weights):
    """Four cues from the shortlist, followed by six dense response fields.

    V is the multiview score, P the patch logit. C, A, M, J compare the four
    fitted reference scores with the calibrated patch logit. Classes outside
    the first twelve receive no local verification, but can still win.
    """
    c = len(v)
    if (
        hundred.shape != (100,)
        or len(np.unique(hundred)) != 100
        or hundred.min() < 0
        or hundred.max() >= c
        or matches.shape != (12, 4)
        or support.shape != (c, 4)
        or not np.array_equal(np.argsort(-v, kind="stable")[:5], hundred[:5])
    ):
        raise ValueError("Invalid nomination list or measurement array")
    inside = hundred[:12]
    detail = np.zeros((c, 4))
    detail[inside, 0] = 1.0
    detail[inside, 1] = v[inside] - v[hundred[4]]
    local = matches[:, 2] - 0.5 * matches[:, 3]
    detail[inside, 2] = local - local.mean()
    ranks = -np.log(np.arange(13, c + 1) / 13.0)
    detail[:, 3] = ranks[88:].mean()
    detail[inside, 3] = 0.0
    detail[hundred[12:], 3] = ranks[:88]
    keys = ("complete", "adaptive", "mean", "joint")
    delta = np.array([weights[k][0] - weights["pooled"][0] for k in keys])
    p = center(patch)
    updates = center(center(support) + p[:, None] * delta)
    return np.column_stack((detail, center(v), p, updates))


def standard(z):
    """Scale each field to unit RMS across classes of this photo."""
    z = z - z.mean(axis=-2, keepdims=True)
    rms = np.sqrt(np.mean(z * z, axis=-2, keepdims=True))
    return z / np.where(rms == 0.0, 1.0, rms)


def precision(z):
    """Multiply by the pseudoinverse of the within-image covariance."""
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    keep = s > np.sqrt(np.finfo(float).eps) * s[0]
    inv = np.divide(len(z), s, out=np.zeros_like(s), where=keep)
    return (u * inv) @ vt


def design(raw, kernel, mean, sd):
    """Direct evidence, responses of related classes, covariance and background corrections."""
    detail, z = raw[:, :4], raw[:, 4:]
    d = detail[:, 0]
    v, p = z[:, 0], z[:, 1]
    outside = (v - np.partition(v, -5)[-5]) * (1.0 - d)
    t = standard(z)
    correction = (t - mean) / sd - t
    x = np.column_stack(
        (detail, d * p, p, z[:, 5], outside, z[:, 2:5], kernel @ z, precision(z), correction)
    )
    if x.shape != (len(raw), len(TERMS)) or not np.isfinite(x).all():
        raise ArithmeticError("Invalid classifier evidence")
    return x


# The original bundle contains multiple fits. Identify the table by its digest
# and read the selected coefficient vector from the adjacent study metadata.
FIT_SHA256 = "481721448c697a852175ee027105724a367e8902be809e8c95c0d236632bb75f"


def parameters(checkpoint):
    if checkpoint.portable:
        return checkpoint.arrays("calibration.npz")
    (key,) = (k for k, v in checkpoint.files.items() if v["sha256"] == FIT_SHA256)
    info = checkpoint.json(key.removesuffix(".npz") + ".json")
    model = checkpoint.arrays(key)
    name = info["proposal"].removeprefix("combined_")
    columns = [c.replace(name + "_", "background_", 1) for c in info["columns"][name]]
    return dict(
        words=model["words"],
        k=model["k"],
        mean=model["mean"],
        sd=model["sd"],
        beta=model[name],
        columns=np.asarray(columns),
    )


class Calibration:
    def __init__(self, checkpoint, refit=None):
        model = parameters(checkpoint)
        self.words, self.kernel = model["words"], model["k"]
        if tuple(model["columns"]) != TERMS:
            raise ValueError("Different feature order")
        if refit is not None:
            with np.load(refit, allow_pickle=False) as f:
                if not np.array_equal(self.words, f["words"]):
                    raise ValueError("Different label order")
                model = {k: f[k] for k in ("beta", "mean", "sd")}
        self.beta, self.mean, self.sd = (model[k] for k in ("beta", "mean", "sd"))
        if (
            self.words.shape != (1000,)
            or not np.all(self.words[1:] > self.words[:-1])
            or self.kernel.shape != (1000, 1000)
            or self.beta.shape != (29,)
            or self.mean.shape != (1000, 6)
            or self.sd.shape != self.mean.shape
            or not self.sd.min() > 0
            or not all(np.isfinite(z).all() for z in (self.beta, self.mean, self.sd, self.kernel))
        ):
            raise ValueError("Incompatible calibration parameters")

    def score(self, raw):
        x = design(raw, self.kernel, self.mean, self.sd)
        return x @ self.beta

    def predict(self, raw):
        return self.words[np.argsort(-self.score(raw), kind="stable")[:5]].tolist()
