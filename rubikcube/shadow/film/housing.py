"""Fixed motor housing seen through the moving Shadow wrist loom.

All coordinates are in the calibrated 1920 x 1080 sensor. Only the static
housing receives these samples. The sleeve, palm, lamp and pendant loop
keep their own materials and participate in the normal ray intersections.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates, shift

# Allow for the subpixel alignment and for the slope of the lower rim.
LEFT, TOP, RIGHT, BOTTOM = 696, 510, 914, 816
WINDOW = np.s_[TOP:BOTTOM, LEFT:RIGHT]


@dataclass(frozen=True)
class Housing:
    color: np.ndarray
    weight: np.ndarray

    def apply(self, paint, depth):
        """Extend the static paint behind the braid without changing reference depth."""
        reference = depth[WINDOW]
        body = reference[..., 1]
        y, x = np.mgrid[TOP:BOTTOM, LEFT:RIGHT]
        alpha = np.where(body == 0, self.weight, (self.weight > 0.0).astype(float))
        old = paint[WINDOW].astype(float)
        sample = old + (self.color - old) * alpha[..., None]

        # When the guide slides sideways, more of the polished vertical
        # pivot is visible. Continue its finish down the same column from
        # just above and below the slot, retaining its vertical reflection.
        shaft = (x < 810) & (x >= 711) & (y >= 527) & (y <= 592)
        # Behind the rail the two exposed edges meet at the fixed
        # feedthrough. Fade the interpolation at the edge of the bearing.
        sx, sy = x[shaft], y[shaft]
        t = np.clip((sy - 533.0) / 46.0, 0.0, 1.0)[:, None]
        metal = (1.0 - t) * paint[533, sx] + t * paint[579, sx]
        edge = np.minimum((sx - 732) / 29.0, (810 - sx) / 8.0)
        border = np.clip(
            np.minimum(edge, np.minimum(588 - sy, sy - 531) / 14.0), 0.0, 1.0
        )[:, None]
        sample[shaft] += border * (metal - sample[shaft])
        selected = (alpha > 0.0) | shaft
        # Negative indices in the material channel address the additional
        # fixed-surface samples. Reference body IDs and depths are unchanged.
        foreground = paint.reshape(-1, 3)
        color = np.vstack([foreground, np.rint(sample[selected]).astype(np.uint8)])
        visibility = depth.copy()
        visibility[WINDOW][selected, 2] = -len(foreground) - np.arange(selected.sum())
        return color, visibility


def housing_survey(read):
    """Register four unobstructed regions from the supplied uncut recording.

    The two extremes of the upper bend and the two extremes of the lower
    fork occur at different times. The offsets were measured on the fixed
    housing to the left of the loom. Positive offsets sample down and right.
    """

    def registered(seconds, dy, dx):
        return shift(read(seconds), (-dy, -dx, 0.0), order=1, mode="nearest")

    upper_left = registered(184.3668, 3.56, 0.16)
    upper_right = registered(29.1168, 1.91, -0.60)
    lower_left = registered(235.6168, 2.54, -0.58)
    lower_right = registered(163.8668, 2.24, -0.64)
    y, x = np.mgrid[TOP:BOTTOM, LEFT:RIGHT]

    def profile(*points):
        return np.interp(y, *np.asarray(points).T)

    def blend(a, b, amount):
        fraction = np.clip(amount, 0.0, 1.0)[..., None]
        return a * (1.0 - fraction) + b * fraction

    # Stay between the two observed silhouettes. At the bottom, a thin
    # strip between the copper tendons remains hidden in both views.
    # Interpolate from the last clear sample on either side along the rim.
    seam = profile((613, 856), (634, 847), (655, 832), (684, 817), (714, 804))
    top = blend(upper_left, upper_right, (x - seam) / 5.0 + 0.5)
    left = profile(
        (688, 817),
        (709, 803),
        (725, 797),
        (744, 793),
        (754, 790),
        (773, 786),
        (784, 780),
        (795, 778),
        (802, 771),
    )
    right = profile(
        (688, 817),
        (709, 803),
        (725, 802),
        (744, 801),
        (754, 800),
        (773, 797),
        (784, 795),
        (795, 785),
        (802, 776),
    )
    slope = np.clip((y - 760) / 19.0, 0.0, 1.0) * 0.215

    def sample(image, dx):
        coords = y - TOP - slope * dx, x - LEFT + dx
        return np.stack(
            [
                map_coordinates(c, coords, order=1, mode="nearest")
                for c in image.transpose(2, 0, 1)
            ],
            axis=-1,
        )

    a = sample(
        blend(upper_left, lower_left, (y - 753) / 13.0), np.minimum(0.0, left - x)
    )
    b = sample(
        blend(upper_right, lower_right, (y - 742) / 14.0), np.maximum(0.0, right - x)
    )
    bottom = blend(a, b, (x - left + 1.0) / (right - left + 2.0))
    color = blend(top, bottom, (y - 695) / 13.0)

    # End the survey at the backplate and the bottom rim of the motor.
    x0 = profile(
        (610, 835),
        (627, 822),
        (650, 810),
        (670, 797),
        (700, 790),
        (741, 780),
        (765, 774),
        (783, 765),
        (801, 746),
        (811, 740),
    )
    x1 = profile(
        (610, 866),
        (630, 887),
        (644, 891),
        (657, 884),
        (663, 867),
        (680, 854),
        (702, 847),
        (727, 844),
        (750, 835),
        (777, 826),
        (790, 819),
        (803, 814),
        (811, 806),
    )
    lip = 624 - 0.18 * (x - 841)
    rim = 803 - 0.22 * (x - 746)
    edge = np.minimum.reduce(
        [(x - x0) / 7.0, (x1 - x) / 7.0, (y - lip) / 6.0, (rim - y) / 4.0]
    )
    # The dark fixed bracket below the guide is visible in the high
    # wrist view. The forearm covers its right edge at the opening.
    bracket = (x >= 777) & (x < 895) & (y >= 592) & (y < 635)
    row = np.maximum(y, np.clip(596 + 0.52 * (x - 825), 592, 611)).astype(int)
    color[bracket] = upper_left[row[bracket] - TOP, x[bracket] - LEFT]
    edge[bracket] = 1.0
    # The metal eye below the moving sleeve is clearest when the lower
    # loop bends to the left. Keep its thin horizontal reflection.
    eye = (x >= 862) & (x <= 892) & (y >= 639) & (y <= 649)
    color[eye] = lower_right[eye]
    edge[eye] = 1.0

    # Continue the measured rim across the small region never seen
    # behind the loop. Both edges have the same slope against the wall.
    border = np.abs(y - rim)
    coverage = np.minimum((x - 753) / 12.0, (818 - x) / 12.0)
    coverage = np.clip(np.minimum(coverage, (9.0 - border) / 5.0), 0.0, 1.0)
    a = sample(lower_left, np.minimum(773 - x, 0))
    b = sample(lower_right, np.maximum(797 - x, 0))
    color = blend(color, blend(a, b, (x - 773) / 24.0), coverage)
    edge = np.maximum(edge, coverage)
    return Housing(color, np.clip(edge, 0.0, 1.0))
