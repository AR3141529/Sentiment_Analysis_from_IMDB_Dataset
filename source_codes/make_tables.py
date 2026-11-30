"""Write CSV and booktabs tables, plus numbers used in the LaTeX prose."""

import json
import unicodedata

import pandas as pd

from src.analysis import NAMES


def tex(value):
    replacements = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                    "{": r"\{", "}": r"\}", "\\": r"\textbackslash{}",
                    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    text = str(value).translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"',
                                               "—": "-", "–": "-", "…": "..."}))
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return "".join(replacements.get(char, char) for char in ascii_text)


def pct(value, decimals=2):
    return f"{100 * value:.{decimals}f}%"


def integer(value):
    return f"{int(value):,}"


def table(output, name, data, headers, align, formatters=None):
    data.to_csv(output / f"{name}.csv", index=False)
    formatters = formatters or {}
    rows = [r"\begin{tabular}{@{}" + align + r"@{}}", r"\toprule",
            " & ".join(headers) + r" \\", r"\midrule"]
    for row in data.itertuples(index=False, name=None):
        values = [tex(formatters.get(column, str)(value)) for column, value in zip(data, row)]
        rows.append(" & ".join(values) + r" \\")
    rows.extend([r"\bottomrule", r"\end{tabular}"])
    (output / f"{name}.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def make_tables(metrics, output):
    with (metrics / "dataset.json").open(encoding="utf-8") as stream:
        dataset = json.load(stream)
    with (metrics / "analysis.json").open(encoding="utf-8") as stream:
        analysis = json.load(stream)
    with (metrics / "versions.json").open(encoding="utf-8") as stream:
        versions = json.load(stream)
    comparison = pd.read_csv(metrics / "comparison.csv")
    grid = pd.read_csv(metrics / "validation_grid.csv")
    sizes = pd.read_csv(metrics / "vocabulary_targets.csv")
    lengths = pd.read_csv(metrics / "length_summary.csv")
    top = pd.read_csv(metrics / "top_coefficients.csv", keep_default_na=False)
    examples = pd.read_csv(metrics / "review_examples.csv")
    diagnostics = pd.read_csv(metrics / "fit_diagnostics.csv")
    confusion = pd.read_csv(metrics / "confusions.csv")
    classes = pd.read_csv(metrics / "class_counts.csv")

    table(output, "class_counts", classes, ["Sentiment", "Raw", "Clean"], "lrr",
          {"sentiment": str.title, "raw": integer, "clean": integer})
    length_labels = ["Sentiment", "$n$", "Mean", "SD", "Min", "$Q_1$", "Median", "$Q_3$", "Max"]
    table(output, "review_lengths", lengths, length_labels, "lrrrrrrrr",
          {"sentiment": str.title, "count": integer, "min": integer, "max": integer,
           **{col: lambda value: f"{value:,.1f}" for col in ["mean", "std", "25%", "50%", "75%"]}})
    frequency = pd.read_csv(metrics / "word_frequencies.csv", keep_default_na=False)
    negative = frequency.loc[frequency["sentiment"].eq("negative")].set_index("rank")
    positive = frequency.loc[frequency["sentiment"].eq("positive")].set_index("rank")
    paired = negative[["word", "count"]].join(positive[["word", "count"]], lsuffix="_negative",
                                             rsuffix="_positive").reset_index()
    table(output, "frequent_words", paired, ["Rank", "Negative", "Count", "Positive", "Count"],
          "rlrlr", {"count_negative": integer, "count_positive": integer})

    records = [{"split": key.title(), **count, "total": sum(count.values())}
               for key, count in dataset["split_counts"].items()]
    table(output, "splits", pd.DataFrame(records), ["Split", "Negative", "Positive", "Total"],
          "lrrr", {key: integer for key in ("negative", "positive", "total")})
    main = comparison.set_index("model").loc[NAMES].reset_index()
    columns = ["model", "validation_accuracy", "test_accuracy", "precision", "recall", "f1",
               "roc_auc", "active"]
    table(output, "model_comparison", main[columns],
          ["Model", "Val. acc.", "Test acc.", "Precision", "Recall", "F1", "ROC-AUC", "Active"],
          "lrrrrrrr",
          {"validation_accuracy": pct, "test_accuracy": pct, "active": integer,
           **{key: lambda value: f"{value:.3f}" for key in ("precision", "recall", "f1", "roc_auc")}})

    columns = ["target", "active", "train_accuracy", "validation_accuracy", "accuracy_loss",
               "vocabulary_reduction"]
    table(output, "vocabulary_sizes", sizes[columns],
          ["Target", "Active words", "Train acc.", "Val. acc.", "Loss (pp)", "Reduction"],
          "lrrrrr", {"active": integer, "target": lambda value: integer(value) if str(value).isdigit()
                     else value, "train_accuracy": pct,
                     "validation_accuracy": lambda value: pct(value, 3),
                     "accuracy_loss": lambda value: f"{100 * value:.3f}",
                     "vocabulary_reduction": lambda value: pct(value, 3)})

    for model, slug in (("Lasso", "lasso"), ("Elastic Net", "elastic")):
        frame = top.loc[top["model"].eq(model)]
        cols = ["rank", "word", "coefficient"]
        positive = frame.loc[frame["direction"].eq("positive"), cols].set_index("rank")
        negative = frame.loc[frame["direction"].eq("negative"), cols].set_index("rank")
        paired = positive.join(negative, how="outer", lsuffix="_positive",
                               rsuffix="_negative").reset_index()
        formats = {f"coefficient_{side}": (lambda value: f"{value:.2f}" if pd.notna(value)
                                                else "") for side in ("positive", "negative")}
        table(output, f"{slug}_coefficients", paired.fillna(
            {"word_positive": "", "word_negative": ""}
        ), ["Rank", "Positive word", "$\\beta_j$", "Negative word", "$\\beta_j$"], "rlrlr",
              formats)

    cols = ["example", "row_id", "intercept", "displayed_word_sum", "other_word_sum",
            "score", "positive_probability"]
    table(output, "review_scores", examples[cols],
          ["Example", "Row", "Intercept", "Shown", "Other", "Score", "$\\hat p$"], "lrrrrrr",
          {column: lambda value: f"{value:.4f}" for column in cols[2:]})
    selected_grid = grid.set_index("fit_id").loc[analysis["fit_ids"].values()].reset_index()
    selected_grid["alpha"] = selected_grid["alpha"].where(selected_grid["model"].ne("Logistic"))
    table(output, "selected_settings", selected_grid[["model", "C", "alpha", "lambda_sum",
                                                       "converged"]],
          ["Model", "$C$", "$\\alpha$", "$\\lambda$", "Converged"], "lrrrr",
          {key: lambda value: "--" if pd.isna(value) else ("infinity" if value == float("inf")
                                                           else f"{value:.5g}")
           for key in ("C", "alpha", "lambda_sum")})
    write_facts(output, dataset, analysis, versions, main, comparison, grid, sizes, lengths,
                top, examples, diagnostics, confusion, frequency)


def write_facts(output, dataset, analysis, versions, main, comparison, grid, sizes, lengths,
                top, examples, diagnostics, confusion, frequency):
    benchmark = main.loc[main["model"].eq("Ridge")].iloc[0]
    baseline = main.loc[main["model"].eq("Logistic")].iloc[0]
    lasso = main.loc[main["model"].eq("Lasso")].iloc[0]
    elastic = main.loc[main["model"].eq("Elastic Net")].iloc[0]
    best_test = main.loc[main["test_accuracy"].eq(main["test_accuracy"].max())]
    best_val = main.loc[main["validation_accuracy"].eq(main["validation_accuracy"].max())]
    best_auc = main.loc[main["roc_auc"].eq(main["roc_auc"].max())]
    lasso_path = grid.loc[grid["model"].eq("Lasso")]
    weak = lasso_path.iloc[-1]
    strong = lasso_path.iloc[0]
    best_path = lasso_path.loc[lasso_path["fit_id"].eq(lasso["fit_id"])].iloc[0]
    elastic_path = grid.loc[grid["fit_id"].eq(elastic["fit_id"])].iloc[0]
    successful = diagnostics.groupby(["model", "C", "alpha"], sort=False).tail(1)
    ridge_confusion = confusion.loc[confusion["model"].eq("Ridge")].set_index(
        ["actual", "predicted"]
    )["count"]
    overlap = {}
    for direction in ("positive", "negative"):
        group = top.loc[top["direction"].eq(direction)]
        overlap[direction] = len(set(group.loc[group["model"].eq("Lasso"), "word"])
                                 & set(group.loc[group["model"].eq("Elastic Net"), "word"]))
    label_lengths = lengths.set_index("sentiment")
    target_index = sizes.assign(target=sizes["target"].astype(str)).set_index("target")
    facts = {
        "RawRows": integer(dataset["raw_rows"]), "RawColumns": dataset["raw_columns"],
        "MissingReviews": dataset["raw_missing_review"], "MissingLabels": dataset["raw_missing_sentiment"],
        "RawDuplicates": integer(dataset["raw_duplicate_rows"]),
        "CleanDuplicates": integer(dataset["clean_duplicate_rows"]),
        "RawConflicts": dataset["raw_conflict_groups"], "CleanConflicts": dataset["clean_conflict_groups"],
        "ConflictRows": dataset["clean_conflict_rows"], "EmptyReviews": dataset["empty_after_cleaning"],
        "CleanRows": integer(dataset["clean_rows"]), "WordsFull": integer(dataset["vocabulary_size"]),
        "TrainNonzeros": integer(dataset["training_nonzeros"]), "TrainDensity": pct(dataset["training_density"]),
        "TrainN": integer(analysis["train_size"]), "TestN": integer(analysis["test_size"]),
        "PositiveMean": f"{label_lengths.loc['positive', 'mean']:.1f}",
        "NegativeMean": f"{label_lengths.loc['negative', 'mean']:.1f}",
        "PositiveMedian": integer(label_lengths.loc["positive", "50%"]),
        "NegativeMedian": integer(label_lengths.loc["negative", "50%"]),
        "LongestReview": integer(label_lengths.loc["overall", "max"]),
        "PositiveMostFrequent": frequency.loc[frequency["sentiment"].eq("positive"), "word"].iloc[0],
        "NegativeMostFrequent": frequency.loc[frequency["sentiment"].eq("negative"), "word"].iloc[0],
        "BestTestModel": " and ".join(best_test["model"]), "BestTestAccuracy": pct(best_test.iloc[0]["test_accuracy"]),
        "BestValModel": " and ".join(best_val["model"]), "BestValAccuracy": pct(best_val.iloc[0]["validation_accuracy"]),
        "BestAUCModel": " and ".join(best_auc["model"]), "BestAUC": f"{best_auc.iloc[0]['roc_auc']:.3f}",
        "RidgeValidation": pct(benchmark["validation_accuracy"]), "RidgeTest": pct(benchmark["test_accuracy"]),
        "RidgeC": f"{grid.loc[grid['fit_id'].eq(benchmark['fit_id']), 'C'].iloc[0]:.5g}",
        "RidgeFalsePositive": integer(ridge_confusion.loc[(0, 1)]),
        "RidgeFalseNegative": integer(ridge_confusion.loc[(1, 0)]),
        "LogisticTest": pct(baseline["test_accuracy"]),
        "LogisticTrain": pct(grid.loc[grid["fit_id"].eq(baseline["fit_id"]), "train_accuracy"].iloc[0]),
        "LassoTest": pct(lasso["test_accuracy"]), "ElasticTest": pct(elastic["test_accuracy"]),
        "LassoBestActive": integer(lasso["active"]), "ElasticBestActive": integer(elastic["active"]),
        "ElasticAlpha": f"{elastic_path['alpha']:.2f}",
        "Cutoff": pct(analysis["validation_cutoff"], 3),
        "AllowedLoss": f"{100 * analysis['delta']:.0f}",
        "NearFiftyActive": integer(target_index.loc["50", "active"]),
        "NearFiftyValidation": pct(target_index.loc["50", "validation_accuracy"]),
        "NearThousandActive": integer(target_index.loc["1000", "active"]),
        "NearThousandValidation": pct(target_index.loc["1000", "validation_accuracy"]),
        "NearTenThousandActive": integer(target_index.loc["10000", "active"]),
        "PathStart": f"{strong['C']:.5g}", "PathEnd": f"{weak['C']:.5g}", "PathLength": len(lasso_path),
        "StrongActive": integer(strong["active"]), "WeakActive": integer(weak["active"]),
        "StrongTrainError": pct(strong["train_error"]), "StrongValError": pct(strong["validation_error"]),
        "WeakTrainError": pct(weak["train_error"]), "WeakValError": pct(weak["validation_error"]),
        "BestLassoValError": pct(best_path["validation_error"]),
        "BestLassoTrainError": pct(best_path["train_error"]),
        "ElasticValError": pct(elastic_path["validation_error"]),
        "ElasticTrainError": pct(elastic_path["train_error"]),
        "UnresolvedFits": int((~successful["converged"]).sum()),
        "WarningsSeen": int((~diagnostics["converged"]).sum()),
        "SharedPositiveWords": overlap["positive"], "SharedNegativeWords": overlap["negative"],
        "SoftwareVersions": ", ".join(f"{name} {number}" for name, number in versions.items()),
    }
    macros = []
    if analysis["sparse_fit_id"] is not None:
        sparse = comparison.loc[comparison["model"].eq("Selected sparse Lasso")].iloc[0]
        sparse_size = sizes.loc[sizes["target"].eq("Selected")].iloc[0]
        sparse_diff = benchmark["test_accuracy"] - sparse["test_accuracy"]
        facts.update({
            "SparseActive": integer(sparse["active"]),
            "SparseReduction": pct(sparse_size["vocabulary_reduction"], 3),
            "SparseValidation": pct(sparse["validation_accuracy"], 3),
            "SparseTest": pct(sparse["test_accuracy"]),
            "SparseValLoss": f"{100 * sparse_size['accuracy_loss']:.3f}",
            "SparseTestLoss": f"{100 * sparse_diff:.2f}",
            "SparseC": f"{sparse_size['C']:.5g}", "SparseLambda": f"{sparse_size['lambda_sum']:.5g}",
        })
        macros.append(r"\SparseFoundtrue")
    else:
        macros.append(r"\SparseFoundfalse")
    for label, key in (("Correct positive", "CorrectPositive"), ("Correct negative", "CorrectNegative"),
                       ("Missed positive", "MissedPositive"), ("Missed negative", "MissedNegative")):
        frame = examples.loc[examples["example"].eq(label)]
        facts[f"{key}Excerpt"] = "No example of this type was available." if frame.empty else frame.iloc[0]["excerpt"]
    for key, value in facts.items():
        macros.append(r"\newcommand{\Result" + key + "}{" + tex(value) + "}")
    (output / "report_facts.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")
