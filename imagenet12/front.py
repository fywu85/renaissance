"""Class measurements preceding the 65,536-coordinate gallery lookup."""

import numpy as np
import torch

from detectors import PANEL, Color, Detectors
from nominations import Nominations
from patches import Patches
from rankings import Ranks, opponent
from sketch import Sketch
from spatial import Spatial, raw_cells
from specialists import Specialists
from wavelet import Wavelet


class Panel:
    def __init__(self, cp, db):
        self.rank = Ranks(cp, db)
        self.heads = Specialists(cp)
        self.det = Detectors(cp)
        self.color = Color(cp, self.rank.colour)
        self.wave = Wavelet(cp, PANEL + "wavelet/")
        self.sketch = Sketch(cp, PANEL + "sketch/")
        self.spatial = Spatial(cp, PANEL + "spatial/")

    def panel(self, blob, query):
        """Compute one row for each of the fifteen classifiers in fitted order."""
        raw = np.empty((15, 1000))
        streams, (raw[0], raw[1]) = self.rank.sources(blob, query)
        raw[2] = self.det.exemplar(self.rank.photos, query)
        raw[[3, 4, 14]] = self.color.scores(blob)
        raw[5:9], original, raw[12] = self.heads.scores(blob)
        cells = raw_cells(blob)[None]
        raw[9] = self.wave.score(blob)
        raw[10] = self.sketch.score(cells)
        raw[11] = self.spatial.score(cells)
        raw[13] = self.det.pair(query, opponent(blob, self.rank.colour))
        return raw, original, streams


class Front(Panel):
    def __init__(self, cp, db):
        super().__init__(cp, db)
        self.nominate = Nominations(cp)
        self.patches = Patches(cp)

    def orders(self, blob, query):
        raw, original, streams = self.panel(blob, query)
        margin, template = self.nominate.orders(raw, original)
        return margin, template, *streams

    @torch.inference_mode()
    def __call__(self, blob):
        x = self.rank.photos.coordinates(blob)
        v, h, s = self.rank.measure(blob, x, self.orders(blob, x))
        q, p = self.patches.measure(blob)
        return q, v, h, s, p
