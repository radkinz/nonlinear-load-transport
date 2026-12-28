"""Plot held-out tracking error from results/fair_comparison.csv."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
LABELS = {
    "pd": "PD",
    "payload_aware_pd": "Payload-aware PD",
    "adaptive_pd": "Adaptive PD",
    "sliding_mode": "Sliding mode",
    "original_baseline_pd": "PD ",
    "original_payload_aware_pd": "Payload-aware PD ",
    "original_adaptive_pd": "Adaptive PD ",
    "original_sliding_mode": "Sliding mode ",
    "original_tuned_pd": "PD, 600/90 ",
    "matched_pd": "PD, 2530/1020 ",
}
TITLES = {
    "braking": "Braking from 0.8 m/s\n(10, 30, 40 kg)",
    "fast_braking": "Braking from 1.5 m/s\n(10 to 40 kg)",
    "straight_line": "Slow straight line\n(10 to 40 kg)",
    "s_curve": "S-curve\n(10 to 40 kg)",
}
BLUE, GRAY, INK, MUTED = "#2a78d6", "#a9a8a2", "#0b0b0b", "#52514e"


def main():
    data = pd.read_csv(RESULTS / "fair_comparison.csv")
    data = data[~data["used_for_tuning"]]
    by_search = (data.groupby(["trajectory", "controller", "seed"])
                 ["rms_error_m"].mean())

    fig, axes = plt.subplots(1, 4, figsize=(13, 4.6), sharey=True)
    # Leave a gap between the tuned and fixed-gain groups.
    y = [0, 1, 2, 3, 4.8, 5.8, 6.8, 7.8, 8.8, 9.8]
    colors = [BLUE] * 4 + [GRAY] * 6
    for ax, (trajectory, title) in zip(axes, TITLES.items()):
        values = [by_search[trajectory, name].median() for name in LABELS]
        ax.barh(y, values, height=0.62, color=colors)
        for position, value in zip(y, values):
            ax.text(value + max(values) * 0.03, position, f"{value:.3f}",
                    va="center", fontsize=9, color=INK)
        ax.set_xlim(0, max(values) * 1.25)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax.tick_params(length=0, colors=MUTED)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color("#d8d7d2")
    axes[0].set_yticks(y, LABELS.values(), color=INK)
    axes[0].invert_yaxis()
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, GRAY)],
               ["Tuned with the same budget (median of 5 searches)",
                "Fixed gains, not retuned"],
               loc="upper left", bbox_to_anchor=(0.01, 0.93), ncol=2,
               frameon=False, fontsize=9)
    fig.suptitle("RMS tracking error on held-out cases, 97 N force limit",
                 x=0.015, ha="left", fontsize=13, color=INK)
    fig.supxlabel("Metres, averaged over payload mass. "
                  "Each panel has its own scale.", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(RESULTS / "fair_comparison.png", dpi=150)


if __name__ == "__main__":
    main()
