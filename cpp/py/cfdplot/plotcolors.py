"""Colour tokens for CFD figures, translated from the TCSM house palette.

Only colour definitions live here, no plotting logic. Use the qualitative palettes for discrete
series (schemes, resolutions), the sequential map for nonnegative fields (density, Mach number)
and the diverging map for signed fields (vorticity, pressure coefficient) centred at zero.
"""

from __future__ import annotations

from matplotlib.colors import LinearSegmentedColormap, ListedColormap

TCSM_COLORS: dict[str, str] = {
    "blue": "#2166AC",
    "deep_blue": "#174A7E",
    "sky_blue": "#67A9CF",
    "cyan": "#2C9FC4",
    "teal": "#008C8C",
    "green": "#1B7837",
    "dark_green": "#176B3A",
    "lime": "#7AAE3F",
    "olive": "#8C8C23",
    "yellow": "#D6B93B",
    "gold": "#D18F16",
    "orange": "#E08214",
    "burnt_orange": "#B35806",
    "vermilion": "#D6604D",
    "red": "#B2182B",
    "crimson": "#9E0142",
    "magenta": "#C51B7D",
    "purple": "#762A83",
    "violet": "#9970AB",
    "brown": "#8C510A",
    "slate": "#5E738A",
    "pink": "#DE77AE",
}

# Neutral/UI colours stay separate from categorical data colours.
TCSM_NEUTRALS: dict[str, str] = {
    "ink": "#202124",
    "black": "#171717",
    "white": "#FFFFFF",
    "grey": "#747B83",
    "mid_grey": "#9AA1A9",
    "light_grey": "#D9DEE4",
    "grid": "#E2E6EA",
    "panel": "#F3F5F7",
    "muted_text": "#626B73",
}

TCSM_ALL_COLORS: dict[str, str] = {**TCSM_COLORS, **TCSM_NEUTRALS}

# Black and grey are reserved for exact solutions and annotations, so they take no series slot.
TCSM_CORE_10: tuple[str, ...] = (
    TCSM_COLORS["blue"],
    TCSM_COLORS["green"],
    TCSM_COLORS["magenta"],
    TCSM_COLORS["red"],
    TCSM_COLORS["orange"],
    TCSM_COLORS["cyan"],
    TCSM_COLORS["purple"],
    TCSM_COLORS["olive"],
    TCSM_COLORS["brown"],
    TCSM_COLORS["slate"],
)

TCSM_EXTENDED_15: tuple[str, ...] = TCSM_CORE_10 + (
    TCSM_COLORS["deep_blue"],
    TCSM_COLORS["teal"],
    TCSM_COLORS["burnt_orange"],
    TCSM_COLORS["violet"],
    TCSM_COLORS["pink"],
)

TCSM_PALETTES: dict[str, tuple[str, ...]] = {
    "core_10": TCSM_CORE_10,
    "extended_15": TCSM_EXTENDED_15,
}

# Colour of the exact (reference) solution in every comparison plot.
EXACT_COLOR = TCSM_NEUTRALS["ink"]

# Signed data: negative = blue, zero = near-white, positive = red. Use with
# TwoSlopeNorm(vcenter=0, ...) so zero is always the neutral midpoint.
TCSM_DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "tcsm_blue_neutral_red",
    (
        (0.00, "#2166AC"),
        (0.25, "#92C5DE"),
        (0.50, "#F7F7F2"),
        (0.75, "#F4A582"),
        (1.00, "#B2182B"),
    ),
    N=256,
)
TCSM_DIVERGING_CMAP.set_bad(TCSM_NEUTRALS["light_grey"])

# Nonnegative magnitudes: pale blue to deep blue.
TCSM_SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list(
    "tcsm_sequential_blue",
    ("#F7FBFF", "#C6DBEF", "#6BAED6", "#2171B5", "#08306B"),
    N=256,
)
TCSM_SEQUENTIAL_CMAP.set_bad(TCSM_NEUTRALS["light_grey"])

# Cluster ids, block ids, image labels. Not for continuous fields.
TCSM_CATEGORICAL_CMAP = ListedColormap(TCSM_CORE_10, name="tcsm_categorical_10")
TCSM_CATEGORICAL_CMAP.set_bad(TCSM_NEUTRALS["light_grey"])


def palette(name: str = "core_10") -> tuple[str, ...]:
    """Return a named immutable qualitative palette."""
    try:
        return TCSM_PALETTES[name]
    except KeyError as exc:
        valid = ", ".join(TCSM_PALETTES)
        raise ValueError(f"unknown palette {name!r}; choose one of: {valid}") from exc


__all__ = [
    "EXACT_COLOR",
    "TCSM_ALL_COLORS",
    "TCSM_CATEGORICAL_CMAP",
    "TCSM_COLORS",
    "TCSM_CORE_10",
    "TCSM_DIVERGING_CMAP",
    "TCSM_EXTENDED_15",
    "TCSM_NEUTRALS",
    "TCSM_PALETTES",
    "TCSM_SEQUENTIAL_CMAP",
    "palette",
]
