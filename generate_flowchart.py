"""Generate a neat simulation flowchart PNG without Graphviz.

Usage:
  python generate_flowchart.py

Outputs:
  models\\simulation_flowchart.png
"""

import os
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon


def _wrap(text: str, width: int) -> str:
    lines = []
    for part in text.split("\n"):
        lines.extend(textwrap.wrap(part, width=width) or [""])
    return "\n".join(lines)


def add_box(ax, xy, w, h, text, fc="#F7F7F7", ec="#333333", fontsize=10, wrap_width=42):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.03,rounding_size=0.08",
        linewidth=1.3,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        _wrap(text, wrap_width),
        ha="center",
        va="center",
        fontsize=fontsize,
    )
    return patch


def add_diamond(ax, center, w, h, text, fc="#FFF3E0", ec="#333333", fontsize=10, wrap_width=30):
    cx, cy = center
    pts = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
    patch = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=1.3)
    ax.add_patch(patch)
    ax.text(cx, cy, _wrap(text, wrap_width), ha="center", va="center", fontsize=fontsize)
    return patch


def arrow(ax, p1, p2, text=None, text_offset=(0, 0)):
    ax.annotate(
        "",
        xy=p2,
        xytext=p1,
        arrowprops=dict(arrowstyle="-|>", color="#444444", linewidth=1.2, shrinkA=3, shrinkB=3),
    )
    if text:
        mx = (p1[0] + p2[0]) / 2 + text_offset[0]
        my = (p1[1] + p2[1]) / 2 + text_offset[1]
        ax.text(mx, my, text, fontsize=9, ha="center", va="center", color="#333333")


def _box_anchors(x, y, w, h):
    return {
        "top": (x + w / 2, y + h),
        "bottom": (x + w / 2, y),
        "left": (x, y + h / 2),
        "right": (x + w, y + h / 2),
        "center": (x + w / 2, y + h / 2),
    }


def _diamond_anchors(cx, cy, w, h):
    return {
        "top": (cx, cy + h / 2),
        "bottom": (cx, cy - h / 2),
        "left": (cx - w / 2, cy),
        "right": (cx + w / 2, cy),
        "center": (cx, cy),
    }


def connector(ax, p1, p2, head=True, lw=1.2):
    if head:
        arrow(ax, p1, p2)
    else:
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#444444", linewidth=lw)


def main():
    out_path = os.path.join("models", "simulation_flowchart.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # Use a larger coordinate system for precise spacing
    fig = plt.figure(figsize=(18, 12))
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 120)
    ax.set_ylim(-25, 140)
    ax.axis("off")

    ax.text(
        60,
        134,
        "EV Charging Station EMS Simulation Flow (LSTM + MPC)",
        ha="center",
        va="center",
        fontsize=18,
        weight="bold",
    )

    # Main column geometry
    x_main, w_main = 15, 90
    h_box = 10

    # Branch geometry
    w_branch, h_branch = 44, 12
    x_left = 6
    x_right = 70

    # Y positions (explicit gaps to avoid overlaps)
    y_start = 120
    y_models = 104
    y_data = 86

    y_valid_c = 72
    valid_w, valid_h = 52, 18

    y_preds = 48

    y_mode_c = 34
    mode_w, mode_h = 52, 18

    # Bottom section moved down so split→branches arrows always go downward
    y_branch = 8
    y_merge = 2

    y_export = -8
    y_done = -18

    # Nodes
    add_box(
        ax,
        (x_main, y_start),
        w_main,
        h_box,
        "Start: run_simulation.py\n(total-days, case-days, skip-days, continuous, outdir)",
        fc="#E8F4FF",
        fontsize=11,
        wrap_width=60,
    )
    start_a = _box_anchors(x_main, y_start, w_main, h_box)

    add_box(
        ax,
        (x_main, y_models),
        w_main,
        h_box,
        "Load trained LSTM models + scalers\n(if unavailable → fallback predictor)",
        fontsize=11,
        wrap_width=62,
    )
    models_a = _box_anchors(x_main, y_models, w_main, h_box)

    add_box(
        ax,
        (x_main, y_data),
        w_main,
        14,
        "Prepare data windows\nPV: load + scale + slice (pv-start-day)\nEV: aggregate to 15-min + slice (ev-start-index + skip-days)",
        fontsize=11,
        wrap_width=64,
    )
    data_a = _box_anchors(x_main, y_data, w_main, 14)

    add_diamond(
        ax,
        (60, y_valid_c),
        valid_w,
        valid_h,
        "Enough PV/EV samples\nfor total-days?",
        fontsize=11,
        wrap_width=28,
    )
    valid_a = _diamond_anchors(60, y_valid_c, valid_w, valid_h)

    # Error box placed far right; connected with an elbow to avoid crossing
    add_box(
        ax,
        (x_right + 40, y_valid_c - 7),
        38,
        12,
        "Stop + print guidance\n(reduce pv-start-day / adjust ev-start-index)",
        fc="#FFE8E8",
        fontsize=10,
        wrap_width=28,
    )
    err_a = _box_anchors(x_right + 40, y_valid_c - 7, 38, 12)

    add_box(
        ax,
        (x_main, y_preds),
        w_main,
        h_box,
        "Build LSTM prediction series (walk-forward)\nscale → predict → inverse-scale",
        fontsize=11,
        wrap_width=66,
    )
    preds_a = _box_anchors(x_main, y_preds, w_main, h_box)

    add_diamond(
        ax,
        (60, y_mode_c),
        mode_w,
        mode_h,
        "continuous?\n(run once vs per-case)",
        fontsize=11,
        wrap_width=24,
    )
    mode_a = _diamond_anchors(60, y_mode_c, mode_w, mode_h)

    add_box(
        ax,
        (x_left, y_branch),
        w_branch,
        h_branch,
        "Per-case mode (default)\nRepeat 4× (7 days):\nrun MPC + baseline",
        fontsize=11,
        wrap_width=28,
    )
    per_a = _box_anchors(x_left, y_branch, w_branch, h_branch)

    add_box(
        ax,
        (x_right, y_branch),
        w_branch,
        h_branch,
        "Continuous mode\nRun 28 days once\nthen split exports",
        fontsize=11,
        wrap_width=28,
    )
    cont_a = _box_anchors(x_right, y_branch, w_branch, h_branch)

    # Merge node
    ax.plot([60], [y_merge], marker="o", color="#444444", markersize=4)

    add_box(
        ax,
        (x_main, y_export),
        w_main,
        8,
        "Export per case: results.csv + summary.json\nplots.png (signals/control/SOC) + cost.png",
        fc="#E8FFE8",
        fontsize=11,
        wrap_width=70,
    )
    export_a = _box_anchors(x_main, y_export, w_main, 8)

    add_box(
        ax,
        (x_main + 10, y_done),
        w_main - 20,
        6,
        "Done: models\\cases\\case_01..case_04",
        fc="#E8FFE8",
        fontsize=12,
        wrap_width=70,
    )
    done_a = _box_anchors(x_main + 10, y_done, w_main - 20, 6)

    # Main vertical connectors
    arrow(ax, start_a["bottom"], models_a["top"])
    arrow(ax, models_a["bottom"], data_a["top"])
    arrow(ax, data_a["bottom"], valid_a["top"])

    # Validation decision
    # yes: straight down to predictions
    arrow(ax, valid_a["bottom"], preds_a["top"])
    ax.text(52, (valid_a["bottom"][1] + preds_a["top"][1]) / 2, "yes", fontsize=10, ha="right", va="center")

    # no: elbow to the right, then into error box
    elbow1 = (valid_a["right"][0] + 6, valid_a["right"][1])
    connector(ax, valid_a["right"], elbow1, head=False)
    arrow(ax, elbow1, err_a["left"])
    ax.text(elbow1[0] - 1, elbow1[1] + 4, "no", fontsize=10, ha="center", va="center")

    # Predictions -> mode decision
    arrow(ax, preds_a["bottom"], mode_a["top"])

    # Mode decision split node (avoids long diagonals)
    split = (60, mode_a["bottom"][1] - 4)
    ax.plot([split[0]], [split[1]], marker="o", color="#444444", markersize=4)
    arrow(ax, mode_a["bottom"], split)

    # Split to branches
    connector(ax, split, (per_a["top"][0], split[1]), head=False)
    arrow(ax, (per_a["top"][0], split[1]), per_a["top"])
    ax.text(per_a["top"][0], split[1] + 2, "no", fontsize=10, ha="center", va="bottom")

    connector(ax, split, (cont_a["top"][0], split[1]), head=False)
    arrow(ax, (cont_a["top"][0], split[1]), cont_a["top"])
    ax.text(cont_a["top"][0], split[1] + 2, "yes", fontsize=10, ha="center", va="bottom")

    # Branches to merge
    connector(ax, per_a["bottom"], (per_a["bottom"][0], y_merge), head=False)
    connector(ax, cont_a["bottom"], (cont_a["bottom"][0], y_merge), head=False)
    connector(ax, (per_a["bottom"][0], y_merge), (60, y_merge), head=False)
    connector(ax, (cont_a["bottom"][0], y_merge), (60, y_merge), head=False)

    # Merge to export to done
    arrow(ax, (60, y_merge), export_a["top"])
    arrow(ax, export_a["bottom"], done_a["top"])

    plt.tight_layout()
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)

    print(f"Flowchart written to: {out_path}")


if __name__ == "__main__":
    main()
