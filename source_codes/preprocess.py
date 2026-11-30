"""Inspect the supplied archive and prepare a common sparse representation."""

from collections import Counter
from hashlib import file_digest
import html
import json
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.sparse import isspmatrix_csr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


SEED = 42
LABELS = {"negative": 0, "positive": 1}
WORD = r"[^\W\d_]+"
TAG = re.compile(r"<!--[\s\S]*?-->|</?[a-z][^>]*>", re.IGNORECASE)
ENTITY = re.compile(r"&(?:[a-zA-Z][a-zA-Z0-9]+|#[0-9]+|#x[0-9a-fA-F]+);")


def clean_text(text):
    text = ENTITY.sub(" ", TAG.sub(" ", html.unescape(text))).lower()
    text = text.replace("’", "'")
    for contraction, expansion in (("can't", "can not"), ("won't", "will not"),
                                   ("shan't", "shall not"), ("ain't", "is not")):
        text = re.sub(rf"\b{contraction}\b", expansion, text)
    text = re.sub(r"n't\b", " not", text)
    return " ".join(re.findall(WORD, text))


def load_reviews(archive, output):
    if not archive.is_file():
        raise FileNotFoundError(f"Place the supplied ZIP at {archive}")
    with archive.open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    with ZipFile(archive) as zipped:
        members = [name for name in zipped.namelist() if name.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError("The ZIP must contain exactly one CSV file.")
        with zipped.open(members[0]) as stream:
            raw = pd.read_csv(stream)
    if set(raw.columns) != {"review", "sentiment"}:
        raise ValueError("Expected the CSV columns review and sentiment.")
    if not set(raw["sentiment"].dropna()).issubset(LABELS):
        raise ValueError("Sentiment labels must be positive or negative.")

    metadata = {
        "archive_sha256": checksum,
        "archive_member": members[0],
        "raw_rows": len(raw),
        "raw_columns": len(raw.columns),
        "raw_missing_review": int(raw["review"].isna().sum()),
        "raw_missing_sentiment": int(raw["sentiment"].isna().sum()),
        "raw_duplicate_rows": int(raw["review"].dropna().duplicated().sum()),
    }
    reviews = raw.dropna().copy()
    reviews.index.name = "row_id"
    reviews["clean"] = reviews["review"].map(clean_text)
    metadata["empty_after_cleaning"] = int(reviews["clean"].eq("").sum())
    reviews = reviews.loc[reviews["clean"].ne("")].copy()
    raw_conflicts = raw.dropna().groupby("review")["sentiment"].nunique().gt(1)
    clean_conflicts = reviews.groupby("clean")["sentiment"].nunique().gt(1)
    conflicting_rows = reviews["clean"].isin(clean_conflicts[clean_conflicts].index)
    reviews.loc[conflicting_rows, ["review", "sentiment", "clean"]].to_csv(
        output / "label_conflicts.csv"
    )
    metadata["raw_conflict_groups"] = int(raw_conflicts.sum())
    metadata["clean_conflict_groups"] = int(clean_conflicts.sum())
    metadata["clean_conflict_rows"] = int(conflicting_rows.sum())
    metadata["clean_duplicate_rows"] = int(reviews["clean"].duplicated().sum())
    reviews = reviews.loc[~conflicting_rows].drop_duplicates(subset="clean").copy()
    reviews["label"] = reviews["sentiment"].map(LABELS).astype(int)
    metadata["clean_rows"] = len(reviews)

    counts = pd.DataFrame({"raw": raw["sentiment"].value_counts(),
                           "clean": reviews["sentiment"].value_counts()})
    counts.reindex(LABELS).rename_axis("sentiment").to_csv(output / "class_counts.csv")
    return reviews, metadata


def save_eda(reviews, output):
    lengths = reviews[["sentiment"]].copy()
    lengths["words"] = reviews["clean"].str.count(" ") + 1
    lengths.to_csv(output / "review_lengths.csv")
    measures = ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
    summary = lengths.groupby("sentiment")["words"].describe()[measures]
    summary.loc["overall"] = lengths["words"].describe()[measures]
    summary.to_csv(output / "length_summary.csv")

    rows = []
    for sentiment, group in reviews.groupby("sentiment"):
        counts = Counter(word for review in group["clean"] for word in review.split())
        total = sum(counts.values())
        ranked = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
        for rank, (word, count) in enumerate(ranked[:20], start=1):
            rows.append((sentiment, rank, word, count, count / total))
    pd.DataFrame(rows, columns=["sentiment", "rank", "word", "count", "token_share"]
                 ).to_csv(output / "word_frequencies.csv", index=False)


def prepare_data(archive, output):
    reviews, metadata = load_reviews(archive, output)
    train, remainder = train_test_split(
        reviews, test_size=0.30, random_state=SEED, stratify=reviews["label"]
    )
    validation, test = train_test_split(
        remainder, test_size=0.50, random_state=SEED, stratify=remainder["label"]
    )
    splits = {"train": train, "validation": validation, "test": test}
    all_ids = [row_id for split in splits.values() for row_id in split.index]
    all_texts = [review for split in splits.values() for review in split["clean"]]
    if (len(set(all_ids)) != len(reviews) or set(all_ids) != set(reviews.index)
            or len(set(all_texts)) != len(reviews)):
        raise RuntimeError("Split integrity check failed.")
    pd.concat([
        split[["label"]].assign(split=name) for name, split in splits.items()
    ]).sort_index().to_csv(output / "split_membership.csv")
    vectorizer = TfidfVectorizer(
        lowercase=False, token_pattern=WORD, ngram_range=(1, 1), max_features=20_000,
        use_idf=True, smooth_idf=True, sublinear_tf=False, norm="l2"
    )
    x_train = vectorizer.fit_transform(train["clean"]).tocsr()
    x_validation = vectorizer.transform(validation["clean"]).tocsr()
    metadata.update({
        "split_counts": {name: {label: int(split["sentiment"].eq(label).sum())
                                for label in LABELS} for name, split in splits.items()},
        "split_disjoint": True,
        "seed": SEED,
        "vocabulary_size": x_train.shape[1],
        "training_nonzeros": x_train.nnz,
        "training_density": x_train.nnz / np.prod(x_train.shape),
        "empty_training_vectors": int(np.count_nonzero(np.diff(x_train.indptr) == 0)),
    })
    if not (isspmatrix_csr(x_train) and isspmatrix_csr(x_validation)):
        raise TypeError("Expected compressed sparse row matrices.")
    pd.DataFrame({"word": vectorizer.get_feature_names_out(), "idf": vectorizer.idf_}
                 ).to_csv(output / "vocabulary.csv", index=False)
    (output / "dataset.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return reviews, train, validation, test, vectorizer, x_train, x_validation
