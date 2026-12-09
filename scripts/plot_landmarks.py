"""Draw the indexed hand in examples/representative.json.

Run from the repository root:
    python scripts/plot_landmarks.py --output-dir docs/assets
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d import proj3d

FINGERS = [
    ("Thumb", range(1, 5), "#c76c13"),
    ("Index", range(5, 9), "#2877a8"),
    ("Middle", range(9, 13), "#298366"),
    ("Ring", range(13, 17), "#ad4054"),
    ("Little", range(17, 21), "#7657a5"),
]
# Label offsets in typographic points, chosen for this example and camera view.
# These move only the text; all landmark coordinates remain unchanged.
LABEL_OFFSETS = [
    (-9, -9), (0, 13), (0, 13), (0, 13), (13, 0),
    (5, 12), (5, 12), (5, 12), (13, 0), (9, 9),
    (5, 12), (5, 12), (13, 0), (18, 8), (8, -18),
    (5, 12), (13, 0), (-12, 5), (-5, -12), (0, -13), (12, 5),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/landmark-plot")
    args = parser.parse_args()
    source = ROOT / "examples/representative.json"
    pose = json.loads(source.read_text())
    points = np.asarray(pose["points_mm"], dtype=float)
    if points.shape != (21, 3) or not np.isfinite(points).all():
        raise ValueError("Expected 21 finite three-dimensional landmarks.")
    if pose["handedness"] != "right":
        raise ValueError("This illustration is configured for the right-hand example.")

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12,
        "text.color": "#18303c", "axes.labelcolor": "#18303c",
        "xtick.color": "#526471", "ytick.color": "#526471",
        "svg.fonttype": "none", "svg.hashsalt": "hand-motion-landmarks-v1",
    })
    fig = plt.figure(figsize=(7, 7), facecolor="white")
    ax = fig.add_axes([.04, .13, .88, .73], projection="3d", proj_type="ortho")
    ax.view_init(elev=24, azim=-85)
    colors = {0: "#344b58"}
    for name, indices, color in FINGERS:
        indices = list(indices)
        xyz = points[indices]
        ax.plot(*xyz.T, color=color, linewidth=2.7)
        ax.scatter(*xyz.T, s=32, color=color, edgecolor="white",
                   linewidth=.8, depthshade=False)
        ax.plot(*points[[0, indices[0]]].T, color="#b3bdc2", linewidth=1.3)
        colors.update({index: color for index in indices})
    ax.scatter(*points[0], s=40, color=colors[0], depthshade=False)

    span = np.ptp(points, axis=0)
    padding = span * .1
    axes = [ax.xaxis, ax.yaxis, ax.zaxis]
    set_limits = [ax.set_xlim, ax.set_ylim, ax.set_zlim]
    for dimension, (axis, set_limit) in enumerate(zip(axes, set_limits)):
        lower = points[:, dimension].min() - padding[dimension]
        upper = points[:, dimension].max() + padding[dimension]
        set_limit(lower, upper)
        ticks = MaxNLocator(4).tick_values(lower, upper)
        axis.set_ticks([tick for tick in ticks if lower <= tick <= upper])
        axis.set_label_text(f"{'XYZ'[dimension]} (mm)")
        axis.labelpad = 9
        axis.pane.fill = False
        axis.pane.set_edgecolor("white")
        axis._axinfo["grid"].update(color="#e5eaed", linewidth=.65)
        axis.line.set_color("#a3afb6")
    ax.set_box_aspect(span + 2 * padding)
    ax.tick_params(labelsize=10, pad=1)
    fig.text(.5, .955, "Hand landmark indexing", ha="center", va="top",
             fontsize=21, weight="bold")
    fig.text(.5, .90, "21 landmarks · right-hand example", ha="center", va="top",
             fontsize=12, color="#526471")
    handles = [Line2D([0], [0], color=color, lw=3, label=name)
               for name, _, color in FINGERS]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .045),
               ncol=5, frameon=False, fontsize=11, columnspacing=1,
               handlelength=1.4, handletextpad=.5)

    fig.canvas.draw()
    annotations = []
    for index, point in enumerate(points):
        projected = proj3d.proj_transform(*point, ax.get_proj())[:2]
        annotation = ax.annotate(
            str(index), projected, xytext=LABEL_OFFSETS[index],
            textcoords="offset points", ha="center", va="center",
            fontsize=13, weight="bold", color=colors[index], zorder=10,
            bbox={"boxstyle": "round,pad=.16", "fc": "white", "ec": "none", "alpha": .95},
            arrowprops={"arrowstyle": "-", "color": colors[index],
                        "linewidth": .65, "shrinkA": 2, "shrinkB": 3},
        )
        annotations.append(annotation)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [item.get_bbox_patch().get_window_extent(renderer) for item in annotations]
    for i, box in enumerate(boxes):
        for j in range(i + 1, len(boxes)):
            if box.overlaps(boxes[j]):
                raise RuntimeError(f"Landmark labels {i} and {j} overlap; adjust their offsets.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_dir / "hand-landmarks.png", dpi=240, facecolor="white")
    fig.savefig(args.output_dir / "hand-landmarks.svg", facecolor="white", metadata={"Date": None})
    provenance = {
        "input": "examples/representative.json",
        "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "generator": "scripts/plot_landmarks.py", "landmarks": 21,
        "coordinate_units": "mm", "coordinate_transform": "none",
        "view": {"elevation_deg": 24, "azimuth_deg": -85, "projection": "orthographic"},
        "label_bounding_boxes_overlap": False,
        "matplotlib": matplotlib.__version__, "numpy": np.__version__,
    }
    (args.output_dir / "hand-landmarks.json").write_text(json.dumps(provenance, indent=2) + "\n")
    plt.close(fig)
    print(f"Saved PNG, SVG and input provenance to {args.output_dir}")
    print("Checked 21 labels: no overlapping label boxes.")


if __name__ == "__main__":
    main()
