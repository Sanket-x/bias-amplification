"""Export a report figure from the measured occupation-classifier results."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from audit_results import LOCAL_RESULTS, RESULTS_DIR, read_result


def plot_measured_results():
    run = read_result(LOCAL_RESULTS)
    if not run:
        raise SystemExit("Run python main_pipeline.py local before generating a figure.")
    keys = ("skew-90", "projection", "skew-50")
    names = ["90:10 baseline", "Embedding projection", "Balanced retraining"]
    colors = ["#274970", "#168074", "#b77628"]
    rows = [run["variants"][key]["metrics"]["gender"] for key in keys]
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
    for axis, title, metric in zip(axes, ("Prediction flip rate", "Macro-F1"), ("flip_rate", "macro_f1")):
        values = [row[metric] for row in rows]
        bars = axis.barh(names, values, color=colors)
        axis.bar_label(bars, [f"{value:.1%}" for value in values], padding=4, fontsize=9)
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_xlim(0, 1.15)
        axis.set_xticks([0, 0.25, 0.5, 0.75, 1], labels=["0%", "25%", "50%", "75%", "100%"])
        axis.invert_yaxis()
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle(f"Gender benchmark · {rows[0]['pairs']} pairs · seed {run['primary_seed']}",
                    fontweight="bold")
    destination = RESULTS_DIR / "occupation_comparison.png"
    figure.savefig(destination, dpi=200, facecolor="white")
    plt.close(figure)
    print(f"Saved {destination}")
    return destination


if __name__ == "__main__":
    plot_measured_results()
