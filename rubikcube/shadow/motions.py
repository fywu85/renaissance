"""Calibrated servo targets and their selection in the measured palm frame."""

from dataclasses import dataclass
from importlib.resources import files

import numpy as np

from .scene import FACES, NORMALS


def calibrated_targets():
    """Return independent copies of the absolute E3M5 servo targets, in radians."""
    with files(__package__).joinpath("motions.npz").open("rb") as stream, np.load(stream) as data:
        return {name: data[name] for name in data.files}


# Outward side normal at the entrance to the supported wrist roll.
WRIST_BEARING = np.deg2rad(-123.0)


def wrist_error(rotation, move):
    """Signed counterclockwise turn still needed to present a side to the wrist."""
    normal = rotation @ NORMALS[FACES.index(move[0])]
    if abs(normal[2]) > 0.50:
        return None
    angle = WRIST_BEARING - np.arctan2(normal[1], normal[0])
    return float(np.rad2deg(np.arctan2(np.sin(angle), np.cos(angle))))


def advance_angle(error_deg):
    """Allow a small overshoot, then wrap a far side into the positive sweep."""
    return error_deg + 360.0 if error_deg < -5.0 else error_deg


@dataclass(frozen=True)
class Pivot:
    """One calibrated approach. Only the final open dwell can be shortened."""

    x: float
    y: float
    degrees: float
    motion: str
    steps: int | None = None
    clockwise: bool = False

    def remaining(self, bearing):
        """Distance left in this pivot's direction on a wrapped bearing."""
        return 360.0 - bearing if self.clockwise else bearing


# Locations in mm and remaining angles in degrees. A pivot with a corner
# near the metacarpals engages different fingers from one over the knuckles.
PIVOTS = (
    Pivot(2, 132, 270, "pivot_clockwise", clockwise=True),
    Pivot(3.5, 126.3, 271, "pivot_clockwise_inward", clockwise=True),
    Pivot(-17.4, 102.4, 338.6, "pivot_clockwise_low", clockwise=True),
    Pivot(1.6, 133.2, 274.7, "pivot_clockwise_wide", clockwise=True),
    Pivot(-22.7, 125.7, 344.6, "pivot_clockwise_return", clockwise=True),
    Pivot(-18, 104, 335, "pivot_clockwise_near", clockwise=True),
    Pivot(-14, 115, 345, "pivot_clockwise_swing", clockwise=True),
    Pivot(-4.5, 103.4, 353.4, "pivot_clockwise_swing", clockwise=True),
    Pivot(4, 127, 180, "pivot_wide"),
    Pivot(7, 117, 136, "pivot_inside"),
    Pivot(4, 125, 128, "pivot_fingers"),
    Pivot(8, 123, 113, "pivot_to_wrist"),
    Pivot(14, 119, 105, "pivot_inside"),
    Pivot(11, 123, 102, "pivot_side", 70),
    Pivot(11, 115, 95, "pivot_side", 70),
    Pivot(11, 128, 92, "pivot_wide"),
    Pivot(5, 128, 90, "pivot_side"),
    Pivot(2.4, 133.7, 91.9, "pivot_side"),
    Pivot(2.1, 133.3, 90.3, "pivot_inside"),
    Pivot(9, 115, 77, "pivot_wide"),
    Pivot(6, 120, 62, "pivot_inside"),
    Pivot(7, 114, 56, "pivot_align", 70),
    Pivot(7, 121, 50, "pivot_corner"),
    Pivot(8.1, 120.4, 48.1, "pivot_near"),
    Pivot(10.5, 119, 50, "pivot_align", 70),
    Pivot(11, 129, 44, "pivot_corner"),
    Pivot(3, 117, 45, "pivot_close"),
    Pivot(8, 118, 43, "pivot_corner"),
    Pivot(8, 125, 43, "pivot_near"),
    Pivot(8, 118, 35, "pivot_to_wrist"),
    Pivot(2.5, 116.9, 33.5, "pivot_to_wrist"),
    Pivot(1, 119, 32, "pivot_close"),
    Pivot(1.3, 115.1, 27.8, "pivot_close"),
    Pivot(9, 123, 26, "pivot_to_wrist"),
    Pivot(5, 118, 21, "pivot_fingers"),
    Pivot(5.1, 114.9, 16.8, "pivot_corner"),
    Pivot(13, 121, 13, "pivot_to_wrist"),
    Pivot(-1.7, 114.2, 12.4, "pivot_fingers"),
    Pivot(8, 120, 10, "pivot_align"),
    Pivot(15, 126, 10, "pivot_to_wrist"),
    Pivot(15, 126.4, 7.2, "pivot_release_wide"),
    Pivot(13, 126, 9, "pivot_outside"),
    Pivot(15, 129, 6, "pivot_outside"),
    Pivot(12, 126, 6, "pivot_release"),
    Pivot(5, 119, 6, "pivot_tip"),
    Pivot(0.4, 114.8, 6, "pivot_wide"),
)


def palm_pivot(error_deg, position):
    """Select a palm turn from the hand location and remaining angle."""
    if error_deg <= 5.0:
        return None
    x, y = 1000.0 * np.asarray(position[:2])
    return min(
        PIVOTS, key=lambda p: (x - p.x) ** 2 + (y - p.y) ** 2 + (0.5 * (error_deg - p.degrees)) ** 2
    )


ROLLS = (
    "roll",
    "roll_after_pivot",
    "roll_from_palm",
    "roll_over_knuckles",
    "roll_inner",
    "roll_across_palm",
    "roll_from_thumb",
    "roll_from_knuckles",
    "roll_from_center",
    "roll_outside",
    "roll_from_little_finger",
    "roll_across_fingers",
)


def wrist_rolls(position, *, adjusted, clockwise):
    """Try the roll suited to the load on the palm first, then other support patterns."""
    x, y = position[:2]
    if clockwise and x < 0.0 and adjusted:
        primary = "roll_from_little_finger"
    elif y < (0.125 if clockwise else 0.121):
        # Start the lift earlier when the cube rests close to the wrist.
        primary = "roll_from_center"
    elif clockwise:
        primary = "roll_after_clockwise"
    elif adjusted:
        primary = "roll_from_palm" if y < 0.130 else "roll_after_pivot"
    elif x > 0.004 and y > 0.132:
        primary = "roll_outside"
    else:
        primary = "roll"
    return primary, tuple(name for name in ROLLS if name != primary)


def palm_yaw(rotation):
    """Heading of the horizontal puzzle axis nearest the open grip direction."""
    sides = rotation @ NORMALS.T
    vertical = np.abs(sides[2])
    level = vertical < 0.5
    if not level.any():
        # During a corner landing every axis can be tilted by at least 30°.
        # Use the flattest axis, retaining ties under cube symmetries. Support
        # and seating still need to be checked before committing any motion.
        level = vertical <= vertical.min() + 1.0e-9
    sides = sides[:, level]
    bearings = np.degrees(np.arctan2(sides[1], sides[0]))
    return float(bearings[np.argmin(abs(bearings + 22.0))])


@dataclass(frozen=True)
class Region:
    """Nominal region of the hand in millimetres and degrees."""

    x: float
    y: float
    yaw: float

    def distance(self, x, y, yaw):
        # On the edge of a 57 mm puzzle one degree spans about half a millimetre.
        angle = (yaw - self.yaw + 45.0) % 90.0 - 45.0
        return (x - self.x) ** 2 + (y - self.y) ** 2 + (0.5 * angle) ** 2


@dataclass(frozen=True)
class Landing(Region):
    motion: str
    phase: str
    alternatives: tuple[str, ...] = ()


@dataclass(frozen=True)
class Grasp(Region):
    suffix: str
    refit: bool


# The same landing calls for the same pull regardless of the colour now on top.
# A long pull from a distal landing can twist the bottom row. Shorten the
# excursion when the corner lies over the gap between two fingers.
RETURNS = (
    Landing(25, 187, -11, "draw_in", "guide_to_palm"),
    Landing(19, 186, 0, "draw_far", "guide_to_palm"),
    Landing(19.4, 187.1, 1.8, "draw_distal", "guide_to_palm"),
    Landing(29, 180, -26, "draw_shallow", "guide_to_palm"),
    Landing(26, 180, -16, "draw_light", "guide_to_palm", ("draw_in",)),
    Landing(22, 177, -13, "draw_inner", "guide_to_palm", ("draw_oblique", "draw_across")),
    Landing(22.7, 172.5, -8.8, "draw_inner", "guide_to_palm", ("draw_oblique", "draw_across")),
    Landing(23, 177, -19, "draw_clockwise", "guide_to_palm"),
    Landing(24, 175, -7.5, "draw_flat", "guide_to_palm"),
    Landing(27, 174, -13, "draw_outside", "guide_to_palm"),
    Landing(25, 173.4, -12.2, "draw_lateral", "guide_to_palm"),
    Landing(17, 171, 9, "draw_angled", "guide_to_palm"),
    Landing(18, 165.2, 12.7, "draw_across_fingers", "guide_to_palm"),
    Landing(10.7, 169.4, -5.4, "draw_little", "guide_to_palm"),
    Landing(23, 164, -13, "short_pull", "short_pull", ("short_pull_light", "short_pull_wide")),
    Landing(23.2, 165.1, -8.4, "short_pull", "short_pull", ("short_pull_light", "short_pull_wide")),
    Landing(21.4, 164.7, -2.3, "short_pull_distal", "short_pull"),
    Landing(25, 163.3, -12.2, "short_pull", "short_pull", ("short_pull_light", "short_pull_wide")),
    Landing(24.7, 162.5, -10.6, "short_pull_extended", "short_pull"),
    Landing(24.4, 163.8, -10.5, "short_pull_far", "short_pull"),
    Landing(23, 161.4, -9.4, "short_pull_outside", "short_pull"),
    Landing(26.2, 160.7, -4.8, "short_pull_lateral", "short_pull"),
    Landing(21, 162, -12, "short_pull", "short_pull"),
    Landing(21.5, 162, -9.5, "short_pull_clockwise", "short_pull"),
    Landing(21, 159, -20, "short_pull_low", "short_pull"),
    Landing(11.7, 161.7, -2.4, "short_pull_little", "short_pull"),
    Landing(21.4, 158, -14.6, "short_pull_flat", "short_pull"),
    Landing(20, 162, -14, "short_pull_inner", "short_pull"),
    Landing(27, 155, -13, "short_pull_outer", "short_pull"),
    Landing(22, 162, -24, "return", "settle_on_fingers"),
    Landing(24, 153, -16, "return_after_pivot", "settle_on_fingers", ("return_wide",)),
    Landing(26, 152.4, -23, "return_outside", "settle_on_fingers"),
    Landing(27.4, 147.6, -20.9, "return_distal", "settle_on_fingers"),
    Landing(26, 151.4, -2.9, "return_lateral", "settle_on_fingers"),
    Landing(24, 151, -35, "return_oblique", "settle_on_fingers"),
    Landing(15, 153, -2, "return_angled", "settle_on_fingers"),
    Landing(15, 150, -4.7, "return_little", "settle_on_fingers"),
    Landing(21, 148.8, -13.5, "return_across_fingers", "settle_on_fingers"),
    Landing(22, 144, -16, "return_shallow", "settle_on_fingers"),
    Landing(22, 144, -27, "return_clockwise", "settle_on_fingers"),
    Landing(24, 145, -13, "return_centered", "settle_on_fingers"),
    Landing(25, 143, -10, "return_flat", "settle_on_fingers"),
    Landing(24.3, 146.5, -10, "return_extended", "settle_on_fingers"),
    Landing(23, 146, -6, "return_light", "settle_on_fingers"),
    Landing(23.2, 146.6, -2.8, "return_far", "settle_on_fingers"),
    Landing(28, 139, -6, "return_outer", "settle_on_fingers"),
    Landing(25, 128, -27, "center", "rotate_in_hand"),
    Landing(26, 125.4, -25, "center_outside", "rotate_in_hand"),
    Landing(23, 131, -29, "center_oblique", "rotate_in_hand"),
    Landing(28, 131, -22, "center_after_pivot", "rotate_in_hand"),
    Landing(18, 126, -23, "center_shallow", "rotate_in_hand"),
    Landing(20, 128, -19, "center_light", "rotate_in_hand"),
    Landing(19.4, 126.1, -17.2, "center_lateral", "rotate_in_hand"),
    Landing(19.4, 127.5, -15.9, "center_across_fingers", "settle_on_fingers"),
    Landing(29.2, 129.7, -28, "center_distal", "rotate_in_hand"),
    Landing(5.9, 118.4, -19.7, "square_across_fingers", "rotate_in_hand"),
    Landing(18.3, 129.5, -18.4, "center_extended", "rotate_in_hand"),
    Landing(23, 126, -20, "center_low", "rotate_in_hand"),
    Landing(22, 126, -24, "center_low", "rotate_in_hand"),
    Landing(21, 125.5, -20.5, "center_flat", "rotate_in_hand"),
    Landing(17, 125, -5, "center_angled", "rotate_in_hand"),
    Landing(26, 130, -13, "tuck", "settle_on_fingers"),
    Landing(8, 124, -14, "square", "rotate_in_hand"),
)

GRASPS = (
    Grasp(5.3, 118.7, -20.4, "_after_roll", False),
    Grasp(7, 120, -26, "_after_pivot", True),
    Grasp(6, 117, -24, "_shallow", True),
    Grasp(4, 120, -22, "_square", True),
    Grasp(5, 118, -24, "_light", True),
    Grasp(5.5, 119.6, -22.4, "_oblique", True),
    Grasp(6, 119, -26, "_outer", True),
    Grasp(6.4, 118, -22.5, "_low", True),
    Grasp(4, 119, -21, "_angled", True),
    Grasp(7.6, 121.5, -25.7, "_offset", True),
    Grasp(5.3, 116.3, -21.5, "_flat", True),
    Grasp(4, 118.9, -21.5, "_extended", True),
    Grasp(5.5, 118.9, -21.1, "_far", True),
    Grasp(6, 117.3, -19.8, "_outside", True),
    Grasp(6.7, 119.5, -22.7, "_little", True),
    Grasp(5.6, 120.1, -21.1, "_lateral", True),
    Grasp(5.2, 117.4, -23.0, "_across_fingers", True),
    Grasp(5.2, 115.7, -21.9, "_distal", True),
)


def nearest_region(regions, position, rotation):
    """Select the nearest hand location and edge angle in the calibration."""
    x, y = position[:2] * 1000.0
    yaw = palm_yaw(rotation)
    return min(regions, key=lambda item: item.distance(x, y, yaw))


def return_motion(position, rotation):
    return nearest_region(RETURNS, position, rotation)
