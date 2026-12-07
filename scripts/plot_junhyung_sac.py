"""Plot the paired SAC pilot curves from the trainer's validation logs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd


def main():
    report = Path(__file__).resolve().parents[1] / "reports/junhyung_sac"
    fig, (returns, success) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for mode, color, marker in [("direct", "#34629A", "o"), ("residual", "#B85C20", "s")]:
        for seed, line in [(1001, "-"), (1002, "--")]:
            path = report / "training" / f"{mode}_{seed}" / "validation.csv"
            history = pd.read_csv(path)
            final = history[history.stage == "final_after_update"]
            assert len(final) == 1 and int(final.iloc[0].train_incremental_steps) == 100_000
            history = history.drop_duplicates("train_incremental_steps", keep="last")
            assert history.train_incremental_steps.tolist() == list(range(20_000, 100_001, 20_000))
            assert history.episodes.eq(10).all()
            for axis, metric in [(returns, "mean_return"), (success, "success_rate")]:
                axis.plot(history.train_incremental_steps / 1000, history[metric],
                          color=color, marker=marker, linestyle=line, markersize=4,
                          label=f"{mode.title()} · seed {seed}")
    for axis in (returns, success):
        axis.set(xlabel="Additional SAC training steps (thousands)", xticks=[20, 40, 60, 80, 100])
        axis.grid(axis="y", alpha=0.22)
    returns.set_ylabel("Mean cumulative return (200 steps)")
    success.set(ylabel="Doors opened (share of 10 positions)", ylim=(-0.03, 1.03))
    success.yaxis.set_major_formatter(PercentFormatter(1))
    fig.legend(*returns.get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
    for extension in ("png", "pdf"):
        fig.savefig(report / f"learning_curves.{extension}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
