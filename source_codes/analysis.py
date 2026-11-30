"""Fit the specified classifiers, select on validation, then evaluate on test."""

from copy import deepcopy
import json
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score,
    roc_curve,
)

from src.preprocess import SEED


ZERO_TOL = 1e-8
DELTA = 0.01
TARGETS = [50, 100, 250, 500, 1000, 2000, 5000, 10000]
NAMES = ["Logistic", "Ridge", "Lasso", "Elastic Net"]


def fit_candidate(model, name, x, y, c, alpha, diagnostics):
    elapsed = 0.0
    initial_budget = model.max_iter
    budgets = [initial_budget] if name == "Logistic" else [initial_budget, 1200]
    for budget in budgets:
        model.set_params(C=c, max_iter=budget)
        start = perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(x, y)
        elapsed += perf_counter() - start
        convergence = [str(item.message) for item in caught
                       if issubclass(item.category, ConvergenceWarning)]
        for item in caught:
            if not issubclass(item.category, ConvergenceWarning):
                warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)
        diagnostics.append({
            "model": name, "C": c, "alpha": alpha, "iteration_budget": budget,
            "iterations": int(np.max(model.n_iter_)), "converged": not convergence,
            "seconds": elapsed, "warning": " | ".join(convergence),
        })
        if not convergence:
            break
        print(f"  {name}, C={c:.6g}, alpha={alpha}: convergence warning at {budget} iterations.",
              flush=True)
    model.set_params(max_iter=initial_budget)
    return elapsed, not convergence


def coefficient_table(words, model, name):
    coefficients = model.coef_[0]
    rows = []
    for direction, sign in (("positive", 1), ("negative", -1)):
        active = np.flatnonzero(sign * coefficients > ZERO_TOL)
        ranked = active[np.lexsort((words[active], -sign * coefficients[active]))][:20]
        for rank, index in enumerate(ranked, start=1):
            rows.append((name, direction, rank, words[index], coefficients[index]))
    return rows


def explain_reviews(model, x_test, test, words, output):
    labels = test["label"].to_numpy()
    scores = model.decision_function(x_test)
    predictions = model.predict(x_test)
    examples, contributions = [], []
    for kind, actual, predicted in (("Correct positive", 1, 1), ("Correct negative", 0, 0),
                                    ("Missed positive", 1, 0), ("Missed negative", 0, 1)):
        candidates = np.flatnonzero((labels == actual) & (predictions == predicted))
        if not candidates.size:
            continue
        # Use the lowest original CSV row ID as a reproducible example rule.
        index = candidates[np.argmin(test.index.to_numpy()[candidates])]
        row = x_test.getrow(index)
        values = row.data * model.coef_[0, row.indices]
        order = np.lexsort((words[row.indices], -np.abs(values)))
        nonzero = order[values[order] != 0]
        visible = nonzero[:8]
        intercept = float(model.intercept_[0])
        total = float(values.sum())
        score = intercept + total
        if not np.isclose(score, scores[index], rtol=0, atol=1e-10):
            raise RuntimeError("Word contributions do not reconstruct the prediction.")
        raw = reformat_excerpt(test["review"].iloc[index])
        examples.append({
            "example": kind, "row_id": int(test.index[index]), "actual": actual,
            "predicted": predicted, "intercept": intercept, "word_sum": total,
            "displayed_word_sum": float(values[visible].sum()),
            "other_word_sum": float(values[nonzero[8:]].sum()),
            "score": score, "positive_probability": float(expit(score)), "excerpt": raw,
        })
        for rank, position in enumerate(nonzero, start=1):
            feature = row.indices[position]
            contributions.append((kind, rank, words[feature], row.data[position],
                                  model.coef_[0, feature], values[position]))
    pd.DataFrame(examples).to_csv(output / "review_examples.csv", index=False)
    pd.DataFrame(contributions, columns=["example", "rank", "word", "tfidf", "coefficient",
                                         "contribution"]
                 ).to_csv(output / "word_contributions.csv", index=False)


def reformat_excerpt(review):
    from html import unescape
    from src.preprocess import TAG

    excerpt = " ".join(TAG.sub(" ", unescape(review)).split())
    return excerpt if len(excerpt) <= 125 else excerpt[:125].rsplit(" ", 1)[0] + "..."


def run_analysis(train, validation, test, vectorizer, x_train, x_val, output):
    y_train = train["label"].to_numpy()
    y_val = validation["label"].to_numpy()
    words = vectorizer.get_feature_names_out()
    p = len(words)
    n = len(y_train)
    diagnostics, rows, paths = [], [], {}
    selected = {}

    def evaluate(model, name, c, alpha):
        elapsed, converged = fit_candidate(model, name, x_train, y_train, c, alpha, diagnostics)
        train_accuracy = accuracy_score(y_train, model.predict(x_train))
        validation_accuracy = accuracy_score(y_val, model.predict(x_val))
        row = {
            "fit_id": len(rows), "model": name, "C": c, "alpha": alpha,
            "lambda_sum": 1 / c,
            "lambda_mean": 1 / (n * c),
            "active": int(np.count_nonzero(np.abs(model.coef_[0]) > ZERO_TOL)),
            "train_accuracy": train_accuracy, "validation_accuracy": validation_accuracy,
            "train_error": 1 - train_accuracy, "validation_error": 1 - validation_accuracy,
            "converged": converged, "fit_seconds": elapsed,
        }
        rows.append(row)
        if name in ("Lasso", "Elastic Net"):
            paths[row["fit_id"]] = deepcopy(model)
        current = selected.get(name)
        # Candidates within each family are fitted from small to large C, except
        # that the three Elastic Net mixing values are fitted in separate paths.
        if current is None or (-validation_accuracy, c, alpha) < (
            -current[0]["validation_accuracy"], current[0]["C"], current[0]["alpha"]
        ):
            selected[name] = (row, deepcopy(model))
        return row

    print("Fitting unpenalized logistic regression and tuning Ridge...", flush=True)
    evaluate(LogisticRegression(C=np.inf, solver="lbfgs", max_iter=600, tol=1e-6),
             "Logistic", np.inf, 0.0)
    for c in (0.1, 0.3, 1, 3, 10, 30, 100):
        evaluate(LogisticRegression(C=c, solver="lbfgs", max_iter=400, tol=1e-7),
                 "Ridge", c, 0.0)

    # Use the free-intercept L1 KKT bound to start the grid at a strong penalty.
    null_gradient = np.max(np.abs(x_train.T @ (y_train.mean() - y_train)))
    c_start = 0.98 / null_gradient
    lasso_cs = np.geomspace(c_start, 60, 42)
    print("Fitting the 42-point Lasso path...", flush=True)
    lasso = LogisticRegression(l1_ratio=1, solver="liblinear", intercept_scaling=100,
                               max_iter=400, tol=3e-4, random_state=SEED)
    lasso_rows = []
    for c in lasso_cs:
        row = evaluate(lasso, "Lasso", c, 1.0)
        lasso_rows.append(row)
        print(f"  Lasso {len(lasso_rows):02d}/{len(lasso_cs)}: C={c:.5g}, "
              f"active={row['active']}, validation={row['validation_accuracy']:.4f}", flush=True)

    print("Fitting three Elastic Net paths...", flush=True)
    for alpha in (0.25, 0.50, 0.75):
        elastic = LogisticRegression(l1_ratio=alpha, solver="saga", warm_start=True,
                                     max_iter=250, tol=1e-3, random_state=SEED)
        for c in (0.01, 0.05, 0.2, 0.7, 2, 6):
            evaluate(elastic, "Elastic Net", c, alpha)
            print(f"  Elastic Net alpha={alpha:.2f}, C={c:g} complete.", flush=True)

    benchmark = selected["Ridge"][0]
    cutoff = benchmark["validation_accuracy"] - DELTA
    qualifying = [row for row in lasso_rows if row["validation_accuracy"] >= cutoff]
    sparse_row = min(qualifying, key=lambda row: (
        row["active"], -row["validation_accuracy"], row["C"]
    )) if qualifying else None
    targets = []
    for target in TARGETS:
        nearest = min(lasso_rows, key=lambda row: (abs(row["active"] - target),
                                                    row["active"], row["C"]))
        targets.append({"target": str(target), **nearest})
    if sparse_row is not None:
        targets.append({"target": "Selected", **sparse_row})
    target_table = pd.DataFrame(targets)
    target_table["accuracy_loss"] = (benchmark["validation_accuracy"]
                                     - target_table["validation_accuracy"])
    target_table["vocabulary_reduction"] = 1 - target_table["active"] / p
    target_table.to_csv(output / "vocabulary_targets.csv", index=False)

    pd.DataFrame(rows).to_csv(output / "validation_grid.csv", index=False)
    coefficient_rows = {fit_id: model.coef_[0] for fit_id, model in paths.items()}
    pd.DataFrame(coefficient_rows, index=pd.Index(words, name="word")).to_csv(
        output / "path_coefficients.csv.gz", compression={"method": "gzip", "mtime": 0}
    )
    pd.DataFrame([(fit_id, model.intercept_[0]) for fit_id, model in paths.items()],
                 columns=["fit_id", "intercept"]).to_csv(output / "path_intercepts.csv", index=False)
    fit_ids = {name: selected[name][0]["fit_id"] for name in NAMES}
    selected_validation = {
        "fit_ids": fit_ids, "sparse_fit_id": None if sparse_row is None else sparse_row["fit_id"],
        "validation_cutoff": cutoff, "delta": DELTA, "zero_tol": ZERO_TOL,
        "vocabulary_size": p,
    }
    (output / "validation_selection.json").write_text(
        json.dumps(selected_validation, indent=2), encoding="utf-8"
    )

    print("Selections saved. Transforming and evaluating the held-out test set...", flush=True)
    x_test = vectorizer.transform(test["clean"]).tocsr()
    y_test = test["label"].to_numpy()
    if sparse_row is not None:
        selected["Selected sparse Lasso"] = (sparse_row, paths[sparse_row["fit_id"]])
    comparison, roc, confusion = [], [], []
    for name, (row, model) in selected.items():
        prediction = model.predict(x_test)
        # Use the fitted logistic log-odds as the ROC score.
        score = model.decision_function(x_test)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, prediction, average="binary", zero_division=0
        )
        comparison.append({
            "model": name, "fit_id": row["fit_id"], "validation_accuracy": row["validation_accuracy"],
            "test_accuracy": accuracy_score(y_test, prediction), "precision": precision,
            "recall": recall, "f1": f1, "roc_auc": roc_auc_score(y_test, score),
            "active": row["active"], "fit_seconds": row["fit_seconds"],
            "converged": row["converged"],
        })
        fpr, tpr, thresholds = roc_curve(y_test, score)
        roc.extend((name, f, t, threshold) for f, t, threshold in zip(fpr, tpr, thresholds))
        matrix = confusion_matrix(y_test, prediction, labels=[0, 1])
        confusion.extend((name, i, j, matrix[i, j]) for i in range(2) for j in range(2))
    pd.DataFrame(comparison).to_csv(output / "comparison.csv", index=False)
    pd.DataFrame(roc, columns=["model", "fpr", "tpr", "threshold"]).to_csv(
        output / "roc.csv", index=False
    )
    pd.DataFrame(confusion, columns=["model", "actual", "predicted", "count"]).to_csv(
        output / "confusions.csv", index=False
    )
    pd.DataFrame(diagnostics).to_csv(output / "fit_diagnostics.csv", index=False)

    # If the sufficiency rule fails, D can still explain the validation-best Lasso.
    interpretation_row, interpretation_model = (
        selected["Selected sparse Lasso"] if sparse_row is not None else selected["Lasso"]
    )
    global_rows = coefficient_table(words, interpretation_model, "Lasso")
    global_rows.extend(coefficient_table(words, selected["Elastic Net"][1], "Elastic Net"))
    pd.DataFrame(global_rows, columns=["model", "direction", "rank", "word", "coefficient"]
                 ).to_csv(output / "top_coefficients.csv", index=False)
    explain_reviews(interpretation_model, x_test, test, words, output)
    summary = {
        **selected_validation,
        "interpretation_fit_id": interpretation_row["fit_id"],
        "train_size": n, "test_size": len(y_test),
        "test_density": x_test.nnz / (x_test.shape[0] * x_test.shape[1]),
    }
    (output / "analysis.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
