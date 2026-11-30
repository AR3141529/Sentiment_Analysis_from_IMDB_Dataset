"""Generate report plots from the numerical output files."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter
import numpy as np
import pandas as pd

from src.analysis import NAMES


BLUE = "#245b85"
RED = "#ab4d42"
TEAL = "#3a816e"
GREY = "#5c6772"
GOLD = "#9f742e"
COLORS = [GREY, BLUE, RED, TEAL]


def save(fig, directory, name):
    for extension in ("pdf", "png"):
        fig.savefig(directory / f"{name}.{extension}", dpi=300)
    plt.close(fig)


def plot_eda(metrics, figures):
    counts = pd.read_csv(metrics / "class_counts.csv", index_col=0)
    lengths = pd.read_csv(metrics / "review_lengths.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.2, 2.65), layout="constrained")
    x = np.arange(len(counts))
    ax.bar(x - 0.17, counts["raw"], 0.32, label="Raw", color=GREY)
    ax.bar(x + 0.17, counts["clean"], 0.32, label="Clean", color=BLUE)
    ax.set(xticks=x, xticklabels=[label.title() for label in counts.index],
           ylabel="Number of reviews", ylim=(0, 29_000), title="Sentiment counts")
    ax.legend(loc="upper center", ncol=2, fontsize=8.5)
    bins = np.geomspace(lengths["words"].min(), lengths["words"].max(), 42)
    for label, color in (("negative", RED), ("positive", BLUE)):
        words = lengths.loc[lengths["sentiment"].eq(label), "words"]
        bx.hist(words, bins=bins, weights=np.full(len(words), 1 / len(words)),
                histtype="step", linewidth=1.6, label=label.title(), color=color)
    bx.set(xscale="log", xlabel="Words per review (log scale)", ylabel="Share per bin",
           title="Review length by sentiment")
    bx.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    bx.legend()
    save(fig, figures, "eda_distribution")

    frequency = pd.read_csv(metrics / "word_frequencies.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2), sharex=True, layout="constrained")
    for ax, label, color in zip(axes, ("negative", "positive"), (RED, BLUE)):
        frame = frequency.loc[frequency["sentiment"].eq(label)].head(12).iloc[::-1]
        ax.barh(frame["word"], frame["token_share"], color=color)
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.set(xlabel="Share of sentiment-class tokens", title=label.title())
    save(fig, figures, "eda_words")


def plot_comparison(metrics, figures, comparison):
    main = comparison.set_index("model").loc[NAMES].reset_index()
    fig, ax = plt.subplots(figsize=(4.15, 2.6), layout="constrained")
    positions = np.arange(len(main))
    ax.scatter(main["validation_accuracy"], positions - 0.12, color=BLUE, label="Validation")
    ax.scatter(main["test_accuracy"], positions + 0.12, color=RED, marker="s", label="Test")
    ax.set(yticks=positions, yticklabels=main["model"], xlabel="Accuracy")
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    ax.legend(fontsize=8.5)
    ax.grid(axis="x", alpha=0.22)
    save(fig, figures, "model_accuracy")

    roc = pd.read_csv(metrics / "roc.csv")
    fig, ax = plt.subplots(figsize=(4.15, 2.6), layout="constrained")
    for row, color, line in zip(main.itertuples(), COLORS, ["--", "-", "-.", ":"]):
        curve = roc.loc[roc["model"].eq(row.model)]
        ax.plot(curve["fpr"], curve["tpr"], color=color, linestyle=line,
                label=f"{row.model} ({row.roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="0.65", linestyle="--", linewidth=1)
    ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="False positive rate",
           ylabel="True positive rate")
    ax.legend(loc="lower right", title="Model (AUC)", fontsize=8.5, title_fontsize=9.5)
    save(fig, figures, "roc_curves")

    counts = pd.read_csv(metrics / "confusions.csv")
    counts = counts.loc[counts["model"].isin(NAMES)]
    vmax = counts["count"].max()
    fig, axes = plt.subplots(1, len(NAMES), figsize=(8.4, 2.08), layout="constrained")
    for ax, name in zip(axes, NAMES):
        matrix = counts.loc[counts["model"].eq(name)].pivot(
            index="actual", columns="predicted", values="count"
        ).to_numpy()
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
        for i, j in np.ndindex(matrix.shape):
            count = matrix[i, j]
            ax.text(j, i, f"{count:,}", ha="center", va="center",
                    color="white" if count > vmax * 0.62 else "#102637")
        ax.set(title=name, xticks=[0, 1], xticklabels=["Neg", "Pos"],
               yticks=[0, 1], yticklabels=["Neg", "Pos"], xlabel="Predicted")
    axes[0].set_ylabel("Actual")
    save(fig, figures, "confusion_matrices")


def plot_paths(metrics, figures, grid, summary):
    lasso = grid.loc[grid["model"].eq("Lasso")].sort_values("lambda_sum")
    elastic = grid.loc[grid["model"].eq("Elastic Net")].sort_values("lambda_sum")
    fit_ids = summary["fit_ids"]
    elastic_alpha = grid.loc[grid["fit_id"].eq(fit_ids["Elastic Net"]), "alpha"].iloc[0]
    best_elastic = elastic.loc[elastic["alpha"].eq(elastic_alpha)]
    coefficients = pd.read_csv(metrics / "path_coefficients.csv.gz", index_col="word",
                               keep_default_na=False)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.05), layout="constrained")
    for ax, path, model in zip(axes, (lasso, best_elastic), ("Lasso", "Elastic Net")):
        chosen = coefficients[str(fit_ids[model])]
        words = list(chosen.nlargest(3).index) + list(chosen.nsmallest(3).index)
        for word, color, line in zip(dict.fromkeys(words), [BLUE, TEAL, GREY, RED, GOLD, "#735b8e"],
                                     ["-", "--", "-.", "-", "--", "-."]):
            ax.plot(path["lambda_sum"], coefficients.loc[word, path["fit_id"].astype(str)],
                    color=color, linestyle=line, label=word)
        ax.axhline(0, color="0.7", linewidth=0.8)
        ax.set(xscale="log", xlabel="Regularization strength (sum-loss λ)",
               ylabel="Coefficient", title=model)
        ax.legend(ncol=2, fontsize=8)
    save(fig, figures, "coefficient_paths")

    fig, ax = plt.subplots(figsize=(7.0, 2.8), layout="constrained")
    ax.plot(lasso["lambda_sum"], lasso["active"], color=BLUE, label="Lasso")
    for (alpha, group), color in zip(elastic.groupby("alpha"), [RED, TEAL, GOLD]):
        ax.plot(group["lambda_sum"], group["active"], color=color, marker=".",
                linestyle="--", label=f"Elastic Net, α={alpha:.2f}")
    ax.set(xscale="log", xlabel="Regularization strength (sum-loss λ)", ylabel="Active words")
    ax.legend(ncol=2)
    save(fig, figures, "active_vs_lambda")

    for x, name, label in (("lambda_sum", "error_vs_lambda", "Regularization strength (sum-loss λ)"),
                           ("active", "error_vs_active", "Active words")):
        fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.75), sharey=True, layout="constrained")
        for ax, path, title in zip(axes, (lasso, best_elastic),
                                   ("Lasso", f"Elastic Net (α={elastic_alpha:.2f})")):
            ordered = path.sort_values(x)
            ax.plot(ordered[x], ordered["train_error"], color=BLUE, marker=".",
                    label="Training")
            ax.plot(ordered[x], ordered["validation_error"], color=RED, marker=".",
                    label="Validation")
            ax.set(xlabel=label, title=title)
            if x == "lambda_sum":
                ax.set_xscale("log")
            else:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
                ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            ax.legend()
        axes[0].set_ylabel("Classification error")
        save(fig, figures, name)


def plot_vocabulary(figures, grid, comparison, summary):
    lasso = grid.loc[grid["model"].eq("Lasso")].sort_values("active")
    benchmark = comparison.loc[comparison["model"].eq("Ridge")].iloc[0]
    sparse = lasso.loc[lasso["fit_id"].eq(summary["sparse_fit_id"])]
    reduction = 1 - lasso["active"] / summary["vocabulary_size"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.5, 3.25), layout="constrained")
    ax.plot(lasso["active"], lasso["validation_accuracy"], color=BLUE, marker=".",
            label="Lasso path")
    ax.axhline(benchmark["validation_accuracy"], color=GREY, linestyle=":",
               label="Ridge benchmark")
    ax.axhline(summary["validation_cutoff"], color=RED, linestyle="--", label="Sufficiency cutoff")
    ax.set(xlabel="Active words (log scale above 50)", ylabel="Validation accuracy")
    ax.set_xscale("symlog", linthresh=50)
    ax.set_xticks([0, 50, 250, 1000, 5000], ["0", "50", "250", "1,000", "5,000"])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    bx.plot(reduction, 100 * (benchmark["validation_accuracy"] - lasso["validation_accuracy"]),
            color=BLUE, marker=".")
    bx.axhline(100 * summary["delta"], color=RED, linestyle="--", label="Allowed loss")
    bx.axhline(0, color=GREY, linestyle=":")
    bx.set(xlabel="Vocabulary reduction", ylabel="Validation accuracy loss (pp)")
    bx.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    if not sparse.empty:
        selected = sparse.iloc[0]
        ax.scatter(selected["active"], selected["validation_accuracy"], marker="D",
                   color=TEAL, zorder=4, label="Selected sparse Lasso")
        bx.scatter(1 - selected["active"]/summary["vocabulary_size"],
                   100 * (benchmark["validation_accuracy"] - selected["validation_accuracy"]),
                   marker="D", color=TEAL, zorder=4, label="Selected sparse Lasso")
    for panel in (ax, bx):
        panel.legend(fontsize=8)
    save(fig, figures, "vocabulary_tradeoff")

    fig, ax = plt.subplots(figsize=(7.0, 2.3), layout="constrained")
    names = ["Ridge benchmark", "Selected sparse Lasso"] if not sparse.empty else ["Ridge benchmark"]
    values = comparison.set_index("model").loc[
        ["Ridge", "Selected sparse Lasso"] if not sparse.empty else ["Ridge"]
    ]
    positions = np.arange(len(names))
    ax.scatter(values["validation_accuracy"], positions - 0.12, color=BLUE, label="Validation")
    ax.scatter(values["test_accuracy"], positions + 0.12, color=RED, marker="s", label="Test")
    ax.set(yticks=positions, yticklabels=names, xlabel="Accuracy", ylim=(len(names)-0.5, -0.5))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    ax.grid(axis="x", alpha=0.22)
    ax.legend()
    save(fig, figures, "sparse_comparison")


def plot_interpretation(metrics, figures):
    top = pd.read_csv(metrics / "top_coefficients.csv", keep_default_na=False)
    for model, filename in (("Lasso", "lasso_words"), ("Elastic Net", "elastic_words")):
        data = top.loc[top["model"].eq(model)]
        fig, axes = plt.subplots(1, 2, figsize=(9.25, 4.25), layout="constrained")
        scale = data["coefficient"].abs().max() * 1.08 if not data.empty else 1
        for ax, direction, color in zip(axes, ("negative", "positive"), (RED, BLUE)):
            group = data.loc[data["direction"].eq(direction)].sort_values("rank", ascending=False)
            ax.barh(group["word"], group["coefficient"], color=color)
            ax.set(xlabel="Log-odds coefficient", title=direction.title(),
                   xlim=(-scale, 0) if direction == "negative" else (0, scale))
        save(fig, figures, filename)

    examples = pd.read_csv(metrics / "review_examples.csv")
    contributions = pd.read_csv(metrics / "word_contributions.csv", keep_default_na=False)
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 4.9), layout="constrained")
    visible = contributions.loc[contributions["rank"].le(8), "contribution"]
    limit = max(0.1, visible.abs().max()) * 1.07
    for ax, kind in zip(axes.flat, ("Correct positive", "Correct negative",
                                   "Missed positive", "Missed negative")):
        example = examples.loc[examples["example"].eq(kind)]
        if example.empty:
            ax.set_title(kind + " (none available)")
            ax.set_axis_off()
            continue
        row = example.iloc[0]
        words = contributions.loc[contributions["example"].eq(kind)].head(8).iloc[::-1]
        ax.barh(words["word"], words["contribution"],
                color=np.where(words["contribution"] > 0, BLUE, RED))
        ax.axvline(0, color=GREY, linewidth=0.8)
        ax.set(title=f"{kind} (row {row['row_id']})", xlabel="Contribution to log-odds",
               xlim=(-limit, limit))
    save(fig, figures, "review_contributions")


def make_plots(metrics, figures):
    plt.rcParams.update({
        "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "medium", "legend.frameon": False, "pdf.fonttype": 42,
    })
    with (metrics / "analysis.json").open(encoding="utf-8") as stream:
        summary = json.load(stream)
    grid = pd.read_csv(metrics / "validation_grid.csv")
    comparison = pd.read_csv(metrics / "comparison.csv")
    plot_eda(metrics, figures)
    plot_comparison(metrics, figures, comparison)
    plot_paths(metrics, figures, grid, summary)
    plot_vocabulary(figures, grid, comparison, summary)
    plot_interpretation(metrics, figures)
