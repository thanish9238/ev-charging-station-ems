"""Generate a 1-day graphical explanation of the MPC behavior from a case results.csv.

Usage (default: Case 1, Day 1):
  python explain_mpc_day.py

Examples:
  python explain_mpc_day.py --case 1 --day 1
  python explain_mpc_day.py --case-dir models\\cases\\case_02 --day 3

Output:
  <case-dir>\\mpc_explain_dayXX.png
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _maybe_import_config():
    try:
        from system_config import GRID_CONFIG, MPC_CONFIG  # type: ignore

        return GRID_CONFIG, MPC_CONFIG
    except Exception:
        return None, None


def _resolve_case_dir(case: int | None, case_dir: str | None) -> Path:
    if case_dir:
        return Path(case_dir)
    if case is None:
        case = 1
    return Path("models") / "cases" / f"case_{case:02d}"


def _col(df: pd.DataFrame, name: str, default: float = np.nan) -> np.ndarray:
    if name not in df.columns:
        return np.full(len(df), default, dtype=float)
    return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)


def _as_str(df: pd.DataFrame, name: str, default: str = "") -> np.ndarray:
    if name not in df.columns:
        return np.full(len(df), default, dtype=object)
    return df[name].astype(str).to_numpy(dtype=object)


def plot_mpc_day(case_dir: Path, day: int = 1, out_path: Path | None = None) -> Path:
    in_csv = case_dir / "results.csv"
    if not in_csv.exists():
        raise FileNotFoundError(f"Missing results.csv: {in_csv}")

    df = pd.read_csv(in_csv)

    if "day" in df.columns:
        day_df = df[df["day"] == day].copy()
    elif "step_in_day" in df.columns:
        day_df = df[df["step_in_day"].between((day - 1) * 96, day * 96 - 1)].copy()
    else:
        # Fallback: first 96 rows
        day_df = df.iloc[:96].copy()

    if len(day_df) == 0:
        raise ValueError(f"No rows found for day={day} in {in_csv}")

    # Try to infer dt (hours) from hour column or fallback to 0.25
    if "hour" in day_df.columns and len(day_df) > 1:
        h = pd.to_numeric(day_df["hour"], errors="coerce").to_numpy(dtype=float)
        dh = np.nanmedian(np.diff(h))
        dt = float(dh) if np.isfinite(dh) and 0.05 <= dh <= 2.0 else 0.25
    else:
        dt = 0.25

    # X axis as hours since start of this day
    if "step_in_day" in day_df.columns:
        x = pd.to_numeric(day_df["step_in_day"], errors="coerce").to_numpy(dtype=float) * dt
        # normalize so day starts at 0
        x = x - float(np.nanmin(x))
    else:
        x = np.arange(len(day_df), dtype=float) * dt

    GRID_CONFIG, MPC_CONFIG = _maybe_import_config()
    p_grid_max = float(GRID_CONFIG["import_limit_kw"]) if GRID_CONFIG and "import_limit_kw" in GRID_CONFIG else 300.0
    Np = int(MPC_CONFIG["prediction_horizon"]) if MPC_CONFIG and "prediction_horizon" in MPC_CONFIG else 24
    Nc = int(MPC_CONFIG["control_horizon"]) if MPC_CONFIG and "control_horizon" in MPC_CONFIG else 6

    # Series
    p_pv = _col(day_df, "p_pv")
    p_ev = _col(day_df, "p_ev")
    pv_pred_next = _col(day_df, "pv_pred_next")
    ev_pred_next = _col(day_df, "ev_pred_next")
    pv_actual_next = _col(day_df, "pv_actual_next")
    ev_actual_next = _col(day_df, "ev_actual_next")

    p_bess = _col(day_df, "p_bess")
    soc = _col(day_df, "soc")
    soc_prev = _col(day_df, "soc_prev")
    soc_plan_next = _col(day_df, "soc_plan_next")

    p_grid = _col(day_df, "p_grid")
    p_grid_plan = _col(day_df, "p_grid_plan")
    baseline_p_grid = _col(day_df, "baseline_p_grid")

    price_buy = _col(day_df, "price_buy")
    price_sell = _col(day_df, "price_sell")
    price_applied = _col(day_df, "price_applied")

    cost = _col(day_df, "cost")
    baseline_cost = _col(day_df, "baseline_cost")
    cum_cost = _col(day_df, "cum_cost")
    baseline_cum_cost = _col(day_df, "baseline_cum_cost")

    tag = _as_str(day_df, "strategy_tag")
    ok = _as_str(day_df, "mpc_success")

    # Strategy coloring
    tag_palette = {
        "charge_offpeak": "#2ca02c",
        "charge_pv_surplus": "#98df8a",
        "charge": "#1f77b4",
        "discharge_peak": "#d62728",
        "discharge": "#ff7f0e",
        "idle_export": "#9467bd",
        "idle": "#7f7f7f",
    }
    tag_colors = np.array([tag_palette.get(t, "#7f7f7f") for t in tag], dtype=object)

    # Figure (ONLY keep old section 4 and 6)
    fig = plt.figure(figsize=(16, 6.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.85], hspace=0.28)

    # (4) Price signals used in cost
    ax4 = fig.add_subplot(gs[0])
    ax4.plot(x, price_buy, label="Buy price", color="#2ca02c", linewidth=2)
    ax4.plot(x, price_sell, label="Sell price", color="#9467bd", linewidth=2)
    if np.any(np.isfinite(price_applied)):
        ax4.plot(x, price_applied, label="Applied price", color="#111111", linestyle=":", linewidth=1.6, alpha=0.9)

    ax4.set_title(
        f"Case {case_dir.name} — Day {day} — Price signals + MPC strategy timeline",
        fontsize=13,
        pad=10,
    )
    ax4.set_ylabel("Price")
    ax4.set_xlim(float(np.nanmin(x)), float(np.nanmax(x)))
    ax4.grid(True, alpha=0.25)
    ax4.legend(ncol=3, fontsize=9, loc="upper right")

    # (6) Strategy tags + optimizer status (categorical timeline)
    ax6 = fig.add_subplot(gs[1], sharex=ax4)
    y0 = np.zeros_like(x)
    ax6.scatter(x, y0, c=tag_colors, s=28)
    ax6.set_yticks([])
    ax6.set_xlabel("Time within day (hours)")
    ax6.grid(True, axis="x", alpha=0.25)

    # Add a compact legend for tags
    handles = []
    for k, c in tag_palette.items():
        handles.append(plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=8, label=k))
    ax6.legend(handles=handles, ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.35))

    # Status text
    succ_rate = None
    if "mpc_success" in day_df.columns:
        s = day_df["mpc_success"].astype(str).str.lower().isin(["true", "1", "yes"]).to_numpy()
        if len(s):
            succ_rate = 100.0 * float(np.mean(s))
    status = f"SLSQP success rate: {succ_rate:.0f}%" if succ_rate is not None else ""
    fig.text(0.01, 0.01, status, fontsize=10)

    if out_path is None:
        out_path = case_dir / f"mpc_explain_day{day:02d}.png"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", type=int, default=1, help="Case number (1..4). Ignored if --case-dir is set")
    ap.add_argument("--case-dir", type=str, default=None, help="Path to case folder containing results.csv")
    ap.add_argument("--day", type=int, default=1, help="1-based day index inside the case")
    args = ap.parse_args()

    case_dir = _resolve_case_dir(args.case, args.case_dir)
    out_path = plot_mpc_day(case_dir=case_dir, day=args.day)
    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()
