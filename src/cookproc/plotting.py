"""Shared colours and figure helpers, so every chart (reports and app) looks the same.

Technique-family colours: one fixed colour per family everywhere.
The 8 main families use a colour-blind-checked categorical palette in its validated order
(validated with the dataviz palette checker: adjacent colours stay distinguishable).
HEAT_OTHER (heat of unstated type) and SETUP (excluded from most analysis) are neutral greys.
"""

import matplotlib.pyplot as plt

from cookproc.utils import load_config, project_path

FAMILY_ORDER = ["PREP", "COMBINE", "ASSEMBLE", "HEAT_DRY", "HEAT_WET", "HEAT_FAT",
                "HEAT_OTHER", "COLD_REST", "FINISH", "SETUP"]

FAMILY_COLORS = {
    "PREP": "#2a78d6",        # blue
    "COMBINE": "#eb6834",     # orange
    "ASSEMBLE": "#1baf7a",    # aqua
    "HEAT_DRY": "#eda100",    # yellow
    "HEAT_WET": "#e87ba4",    # magenta
    "HEAT_FAT": "#008300",    # green
    "HEAT_OTHER": "#8a8984",  # grey (neutral: method not stated)
    "COLD_REST": "#6250d6",   # violet
    "FINISH": "#e34948",      # red
    "SETUP": "#c3c2b7",       # light grey (neutral)
}

# Categorical palette for anything that is not a family (clusters, cuisines in small comparisons).
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
OTHER_GRAY = "#b5b4ad"
# Archetype colours: first 8 clusters (by size) get palette colours, any further clusters are grey.
ARCHETYPE_COLORS = CATEGORICAL + [OTHER_GRAY] * 20

# Single-hue blue ramp (light -> dark) for heatmaps of magnitudes.
SEQUENTIAL_BLUES = ["#f3f7fd", "#c9dcf5", "#8fb8ea", "#4f8fdc", "#2a78d6", "#1d5aa6", "#123c70"]
# Diverging: orange (negative) - grey midpoint - blue (positive)
DIVERGING = ["#b5461c", "#eb6834", "#f4b79c", "#e8e7e3", "#9ec2ee", "#2a78d6", "#1d5aa6"]

TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e6e5e1"


def style_matplotlib() -> None:
    """Quiet axes, light grid, grey text."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#8a8984", "axes.labelcolor": TEXT_SECONDARY, "axes.titlecolor": TEXT_PRIMARY,
        "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
        "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
        "font.size": 9,
    })


def save_matplotlib(fig, name: str) -> None:
    """Save a figure as PNG into reports/figures/ and close it."""
    folder = project_path(load_config()["paths"]["figures_dir"])
    fig.tight_layout()
    fig.savefig(folder / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
