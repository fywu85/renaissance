"""Stack fifteen sources using four disjoint groups of training photographs."""

import numpy as np
import torch

from detectors import PANEL
from front import Panel
from nominations import (
    TRANSFER,
    Nominations,
    Template,
    describe,
    margin_terms,
    reference_profiles,
    template_terms,
)
from photos import GLOBAL
from rankings import ARBITER, features, proposal_terms
from training.ranking import binary, conditional, rank_prior
from training.solvers import multiclass
from training.store import slices


def orders(raw, original=None):
    """The two profile heads differ only in the two larger SVM training sets."""
    values = np.argsort(-raw, axis=-1, kind="stable")[..., :100].astype(np.uint16)
    if original is not None:
        values[:, [6, 8]] = np.argsort(-original, axis=-1, kind="stable")[..., :100]
    return values


def profile_folds(labels):
    """Choose one photograph per class for each query fold."""
    folds = np.empty(len(labels), np.int16)
    for c in np.unique(labels):
        ids = np.flatnonzero(labels == c)
        if len(ids) != 5:
            raise ValueError("Expected five profiles per class")
        folds[np.random.default_rng([22706849, int(c)]).permutation(ids)] = np.arange(5)
    return folds


def fit_templates(order, labels, classes=1000):
    """Learn coefficients on comparisons to the other four folds only."""
    folds = profile_folds(labels)
    x = np.empty((len(labels), classes, 60), np.float32)
    prior = np.empty(x.shape[:2], np.float32)
    for held in range(5):
        others = folds != held
        reference = reference_profiles(order[others], labels[others], classes)
        query = np.flatnonzero(~others)
        for sl in slices(len(query), 64):
            i = query[sl]
            offset, terms = template_terms(order[i], reference)
            prior[i], x[i] = offset.numpy(), terms.numpy()
    return multiclass(x, labels, prior, penalty=0.001 * len(labels), standardize=False)


def fit_margins(raw, base, labels):
    ids, ranks, offset, shapes, _ = describe(raw, base)
    top = np.median(shapes[:, :, 0] - shapes[:, :, 19], axis=0)
    other = np.mean(shapes[:, :, 0] - shapes[:, :, -1], axis=0)
    width = np.where(top > 1e-12, top, np.maximum(other, 1e-12))
    terms = margin_terms(ranks, offset, shapes, width)
    weights = conditional(ids, terms, offset, labels, 0.001)
    return dict(width=width, genuine=weights)


def train_profiles(run, support, calibration, held):
    y = run.labels[held["fusion"]]
    labels = run.labels[held["profiles"]].astype(np.int16)
    for large, folder, key in (
        (True, TRANSFER + "templates/", "coefficients"),
        (False, PANEL, "template-coefficients"),
    ):
        name = folder + key + ".npz"
        if run.cp.exists(name):
            continue

        order = orders(support[:, :15], None if large else support[:, 15:17])
        run.cp.save(folder + "reference-profiles.npz", dict(order=order, labels=labels))
        weights = fit_templates(order, labels)
        run.cp.save(name, dict(templates=weights))

    name = TRANSFER + "margin-weights.npz"
    if not run.cp.exists(name):
        template = Template(run.cp, TRANSFER + "templates/", "coefficients")
        raw = calibration[:, :15]
        base = np.vstack([template.scores(orders(raw[sl])) for sl in slices(len(y), 64)])
        run.cp.save(name, fit_margins(raw, base, y))


def arbiter(top, five, context, labels):
    """Only comparisons where one side is right have a binary training target."""
    row, pos, _, cols = features(top, five, context)
    alternate = top[row, pos] == labels[row]
    decided = alternate | (top[row, 0] == labels[row])
    if not decided.any() or np.unique(alternate[decided]).size != 2:
        raise ValueError("Insufficient informative disagreements")
    importance = 1 / np.bincount(row, minlength=len(top))[row]
    coef, _ = binary(
        np.column_stack(cols)[decided], alternate[decided].astype(float), importance[decided], 0.02
    )
    return coef


def train_arbiter(run, sample, rows, spectrum):
    nomination = Nominations(run.cp)
    y = run.labels[rows]
    examples = []
    for one in sample:
        margin, template = nomination.orders(one[:15], one[15:17])
        streams = (margin, template, *one[17, :300].reshape(3, 1, 100).astype(np.uint16))
        examples.append(proposal_terms(one[17, None, 300:412], streams, spectrum))
    top, five, context = (np.concatenate(v) for v in zip(*examples, strict=True))
    run.cp.save(ARBITER, dict(photo_and_ranks=arbiter(top, five, context, y)))

    # Use full 1,000-class template ranks to identify the tail of the rank prior.
    scores = np.vstack(
        [
            nomination.target.scores(orders(sample[sl, :15], sample[sl, 15:17]))
            for sl in slices(len(sample), 64)
        ]
    )
    ranked = np.argsort(-scores, axis=1, kind="stable")
    position = (ranked == y[:, None]).argmax(1) + 1
    prior, _ = rank_prior(position)
    for folder, key in ((run.work, "global-calibration.npz"), (run.cp, GLOBAL + "small.npz")):
        folder.save(key, {**folder.arrays(key), "prior": np.asarray(prior)})


def train(run, held):
    from rankings import descriptor

    panel = Panel(run.cp, run.db)

    @torch.inference_mode()
    def measurement(blob):
        query = panel.rank.photos.coordinates(blob)
        raw, original, streams = panel.panel(blob, query)
        # The last row packs the three top-100 lists and the 112 thumbnail features.
        tail = np.zeros(1000)
        tail[:300] = np.concatenate(streams).ravel()
        tail[300:412] = descriptor(blob)
        return np.vstack((raw, original, tail))

    def rows(which):
        ids = held[which]
        data = run.features("panel/" + which, ids, measurement, float, step=16)
        return data.get(np.arange(len(ids)))

    train_profiles(run, rows("profiles"), rows("fusion"), held)
    train_arbiter(run, rows("arbiter"), held["arbiter"], panel.rank.spectrum)
    # These fits use only held-out responses. Preserve them across the visual refit.
    for key in (
        TRANSFER + "templates/reference-profiles.npz",
        TRANSFER + "templates/coefficients.npz",
        PANEL + "reference-profiles.npz",
        PANEL + "template-coefficients.npz",
        TRANSFER + "margin-weights.npz",
        ARBITER,
    ):
        run.model.save(key, run.cp.arrays(key))
