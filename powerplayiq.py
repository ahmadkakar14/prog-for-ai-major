"""PowerplayIQ: helper functions for data loading, features, training and evaluation.

Data source: Cricsheet ball-by-ball JSON (https://cricsheet.org). Check the licence
on the site and cite it with your access date in the dataset audit.

Design choices (explain these in your report and viva):
* Only FIRST innings are used. In the second innings the target is known, which
  changes the problem.
* Only information from overs 1-6 is used as input, so the final total never leaks in.
* The train/test split is made by match_id, so no match is in both sets.
"""
from __future__ import annotations

import json
import urllib.request
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GroupShuffleSplit

POWERPLAY_OVERS = 6
FEATURES = ["runs_pp", "wickets_pp", "boundaries_pp", "dot_ball_pct_pp"]  # same order as the web demo
BASIC_FEATURES = ["runs_pp", "wickets_pp"]
DOWNLOAD_URLS = {  # confirm these on https://cricsheet.org/downloads/ before use
    "t20s": "https://cricsheet.org/downloads/t20s_json.zip",
    "psl": "https://cricsheet.org/downloads/psl_json.zip",
    "ipl": "https://cricsheet.org/downloads/ipl_json.zip",
}


# ---------------------------------------------------------------- loading
def download_dataset(name: str, dest: Path) -> int:
    """Download a Cricsheet zip and extract its JSON files into dest. Returns file count."""
    if name not in DOWNLOAD_URLS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from {list(DOWNLOAD_URLS)}.")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(DOWNLOAD_URLS[name], headers={"User-Agent": "Mozilla/5.0"})
    zip_path = dest / f"{name}.zip"
    try:
        with urllib.request.urlopen(request, timeout=120) as resp, open(zip_path, "wb") as out:
            out.write(resp.read())
    except OSError as err:
        raise RuntimeError(f"Download failed ({err}). Download the zip manually from "
                           f"cricsheet.org and unzip it into {dest}.") from err
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
    return len(list(dest.glob("*.json")))


def _is_legal(delivery: dict) -> bool:
    extras = delivery.get("extras", {})
    return "wides" not in extras and "noballs" not in extras


def summarise_innings(innings: dict, info: dict, match_id: str):
    """Turn one first innings into one feature row. Returns None if it should be skipped."""
    overs = innings.get("overs", [])
    final_total = wickets_total = 0
    pp = {"runs": 0, "wickets": 0, "boundaries": 0, "dots": 0, "legal": 0}
    for position, over in enumerate(overs):
        over_no = over.get("over", position)  # Cricsheet counts overs from 0
        for d in over.get("deliveries", []):
            runs = d.get("runs", {})
            total = runs.get("total", 0)
            n_wk = len(d.get("wickets", []))
            final_total += total
            wickets_total += n_wk
            if over_no < POWERPLAY_OVERS:
                pp["runs"] += total
                pp["wickets"] += n_wk
                batter = runs.get("batter", 0)
                if batter in (4, 6) and not runs.get("non_boundary", False):
                    pp["boundaries"] += 1
                if _is_legal(d):
                    pp["legal"] += 1
                    if total == 0:
                        pp["dots"] += 1
    if pp["legal"] != POWERPLAY_OVERS * 6:  # innings ended or was cut inside the powerplay
        return None
    if len(overs) < info.get("overs", 20) and wickets_total < 10:  # shortened, e.g. by rain
        return None
    dates = info.get("dates", [])
    return {
        "match_id": match_id,
        "date": dates[0] if dates else None,
        "venue": info.get("venue"),
        "runs_pp": pp["runs"],
        "wickets_pp": pp["wickets"],
        "boundaries_pp": pp["boundaries"],
        "dot_ball_pct_pp": 100.0 * pp["dots"] / pp["legal"],
        "final_total": final_total,
    }


def parse_match(path: Path):
    """Read one Cricsheet JSON file. Returns a feature row dict, or None to skip."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    info = data.get("info", {})
    if info.get("match_type") not in ("T20", "IT20"):
        return None
    if info.get("overs", 20) != 20:
        return None
    innings = data.get("innings", [])
    if not innings or innings[0].get("super_over"):
        return None
    return summarise_innings(innings[0], info, Path(path).stem)


def load_matches(data_dir) -> tuple[pd.DataFrame, dict]:
    """Load every JSON match in data_dir. Returns (dataframe, counts of what was skipped)."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data folder not found: {data_dir}")
    files = sorted(data_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No .json match files in {data_dir}")
    rows, counts = [], {"files": len(files), "kept": 0, "skipped": 0, "unreadable": 0}
    for path in files:
        try:
            row = parse_match(path)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            counts["unreadable"] += 1
            continue
        if row is None:
            counts["skipped"] += 1
        else:
            rows.append(row)
            counts["kept"] += 1
    if not rows:
        raise ValueError("No usable T20 first innings found. Check the data folder.")
    return pd.DataFrame(rows), counts


# ---------------------------------------------------------------- cleaning
def validate_columns(df: pd.DataFrame, required) -> None:
    """Raise a clear error if columns are missing or the table is empty."""
    if df is None or df.empty:
        raise ValueError("The data frame is empty.")
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")


def clean_matches(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop duplicates, missing values and impossible values. Returns (clean df, report)."""
    validate_columns(df, FEATURES + ["match_id", "final_total"])
    report = {"rows_in": len(df)}
    df = df.drop_duplicates(subset="match_id")
    report["after_duplicates"] = len(df)
    df = df.dropna(subset=FEATURES + ["final_total"])
    report["after_missing"] = len(df)
    valid = ((df[FEATURES] >= 0).all(axis=1) & (df["dot_ball_pct_pp"] <= 100)
             & (df["boundaries_pp"] * 4 <= df["runs_pp"]) & (df["final_total"] >= df["runs_pp"]))
    df = df[valid].copy()
    report["after_impossible_values"] = len(df)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df.empty:
        raise ValueError("No rows left after cleaning.")
    return df.reset_index(drop=True), report


def add_target(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """high_score = 1 if the final total reaches the threshold."""
    validate_columns(df, ["final_total"])
    return df.assign(high_score=(df["final_total"] >= threshold).astype(int))


# ---------------------------------------------------------------- splitting
def split_by_match(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """Random split where each match_id lands entirely in train or test."""
    validate_columns(df, ["match_id"])
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, groups=df["match_id"]))
    return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()


def split_by_time(df: pd.DataFrame, test_size: float = 0.2):
    """Train on the oldest matches, test on the newest (more realistic than random)."""
    validate_columns(df, ["date"])
    ordered = df.dropna(subset=["date"]).sort_values("date")
    cut = int(len(ordered) * (1 - test_size))
    return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()


def assert_no_overlap(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Leakage guard: fail loudly if a match is in both train and test."""
    shared = set(train_df["match_id"]) & set(test_df["match_id"])
    if shared:
        raise AssertionError(f"{len(shared)} matches appear in both train and test.")


# ---------------------------------------------------------------- evaluation
def evaluate(model, X, y) -> dict:
    """Accuracy, precision, recall, F1 for the high_score class, macro F1, confusion matrix."""
    pred = model.predict(X)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


# ---------------------------------------------------------------- plots
def eda_plots(df: pd.DataFrame, threshold: float, outdir) -> list[Path]:
    """Save four EDA figures (use TRAIN data only). Interpret each one in the report."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    files = []

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(df["final_total"], bins=25, color="#2f6b4f")
    ax.axvline(threshold, color="#b3202a", linestyle="--", label=f"threshold = {threshold:g}")
    ax.set(title="Distribution of first-innings totals", xlabel="Final total", ylabel="Matches")
    ax.legend()
    files.append(outdir / "fig1_final_totals.png")
    fig.savefig(files[-1], dpi=150, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(df["runs_pp"], df["final_total"], s=12, alpha=0.5, color="#2f6b4f")
    ax.set(title="Powerplay runs vs final total", xlabel="Runs in overs 1-6", ylabel="Final total")
    files.append(outdir / "fig2_powerplay_vs_total.png")
    fig.savefig(files[-1], dpi=150, bbox_inches="tight"); plt.close(fig)

    capped = df["wickets_pp"].clip(upper=4)
    groups = [df.loc[capped == w, "final_total"] for w in sorted(capped.unique())]
    labels = [f"{int(w)}+" if w == 4 else str(int(w)) for w in sorted(capped.unique())]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot(groups, tick_labels=labels)
    ax.set(title="Final total by wickets lost in the powerplay", xlabel="Wickets in overs 1-6",
           ylabel="Final total")
    files.append(outdir / "fig3_wickets_boxplot.png")
    fig.savefig(files[-1], dpi=150, bbox_inches="tight"); plt.close(fig)

    counts = df["high_score"].value_counts().reindex([0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["Below threshold (0)", "At or above (1)"], counts.values, color=["#5b6b63", "#b3202a"])
    ax.set(title="Class balance of high_score", ylabel="Matches")
    files.append(outdir / "fig4_class_balance.png")
    fig.savefig(files[-1], dpi=150, bbox_inches="tight"); plt.close(fig)
    return files


# ---------------------------------------------------------------- export
def export_logistic_config(pipeline, features, threshold, test_f1, path) -> None:
    """Write the logistic model's numbers to JSON for the Netlify demo."""
    if list(features) != FEATURES:
        raise ValueError(f"The web demo expects exactly these features in order: {FEATURES}")
    scaler = pipeline.named_steps["standardscaler"]
    clf = pipeline.named_steps["logisticregression"]
    config = {
        "placeholder": False,
        "threshold_label": f"a first-innings total of {threshold:g} or more",
        "features": list(features),
        "means": scaler.mean_.tolist(),
        "stds": scaler.scale_.tolist(),
        "coefs": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
        "test_f1": float(test_f1),
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2)
