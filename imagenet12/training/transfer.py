"""Regenerate the four calibration tables from training data and solve for the final head."""

import numpy as np
import torch

import fit
from calibration import TERMS, Calibration
from front import Panel
from nominations import Nominations
from training import patch_heads, reference
from training.store import Parameters


def training_names(run, rows):
    return np.asarray(
        [
            f"train/{word}/{word}_{number}.JPEG"
            for word, number in zip(
                run.words[run.labels[rows]], run.db.rows["train_ids"][rows], strict=True
            )
        ]
    )


def patch_measurements(run, held):
    rows = held["transfer"]
    destination = Parameters(run.root / "measurements")
    patch, transfer = patch_heads.fit_spatial(run, held)
    support = reference.fit_support(run, held, patch, transfer)
    photos = training_names(run, rows)
    destination.save(
        "patch.npz", dict(photos=photos, words=run.words, labels=run.labels[rows], patch=transfer)
    )
    destination.save(
        "gallery.npz", dict(photos=photos, classes=run.words, support=support.transpose(2, 0, 1))
    )


def proposal_measurements(run, held):
    panel = Panel(run.cp, run.db)
    nominate = Nominations(run.cp)
    rows = held["transfer"]
    destination = Parameters(run.root / "measurements")

    @torch.inference_mode()
    def measure(blob):
        query = panel.rank.photos.coordinates(blob)
        raw, original, streams = panel.panel(blob, query)
        margin, template = nominate.orders(raw, original)
        v, h, s = panel.rank.measure(blob, query, (margin, template, *streams))
        return np.concatenate((v, h, s.ravel()))

    data = run.features("transfer-proposals", rows, measure, float, step=8)
    z = data.get(np.arange(len(rows)))
    ids = dict(names=training_names(run, rows), classes=run.words)
    destination.save(
        "proposals.npz",
        dict(
            **ids,
            hundred=z[:, 1000:1100].astype(np.int32),
            stats=z[:, 1100:].reshape(len(rows), 12, 4),
        ),
    )
    destination.save("multiview.npz", dict(**ids, parent=z[:, :1000]))


def calibrate(run):
    settings = run.model.json(reference.SETTINGS)
    tables = [
        run.root / "measurements" / (k + ".npz")
        for k in ("patch", "gallery", "proposals", "multiview")
    ]
    raw, y, words = fit.measurements(settings["support"], *tables)
    # Copy only the first of the thirteen matrices before solving the constrained regression.
    proto = run.model.arrays(reference.DIRECTIONS)["basis"][0].copy()
    kernel = reference.class_kernel(proto)
    params = fit.fit(raw, y, kernel)
    run.model.save(
        "calibration.npz", dict(words=words, k=kernel, columns=np.asarray(TERMS), **params)
    )
    head = Calibration(run.model)
    for index in (0, len(y) - 1):
        if not np.isfinite(head.score(raw[index])).all():
            raise ArithmeticError("Invalid transfer classifier")
