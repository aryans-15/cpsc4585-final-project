import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COMPARISONS = [
    ("M1", "M0"), ("M2", "M1"), ("M3", "M2"), ("HMM", "M2"),
    ("M1d", "M1"), ("M1d+", "M1"), ("M2d+", "M1d+"), ("M1d+", "market"),
    ("M1d-cp", "M1d"), ("M1d-cps", "M1d-cp"), ("M1d-cp", "market"),
]


def log_score(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return y * np.log(p) + (1 - y) * np.log(1 - p)


def compare(scores, pairs):
    rows, differences = [], {}
    for a, b in pairs:
        if a not in scores or b not in scores:
            continue
        difference = (scores[a] - scores[b]).dropna().groupby("meeting").mean()
        if difference.empty:
            continue
        differences[f"{a} - {b}"] = difference
        rows.append({
            "comparison": f"{a} - {b}",
            "difference": difference.mean(),
            "standard_error": difference.sem(),
            "meetings_better": f"{(difference > 0).sum()}/{len(difference)}",
        })
    return pd.DataFrame(rows).round(4), differences


def score_transcripts(predictions, out):
    predictions = predictions.assign(score=log_score(predictions.p, predictions.settled))
    scores = predictions.pivot(index=["meeting", "ticker"], columns="model", values="score")
    meetings = scores.index.get_level_values("meeting")
    pairs = [("M1d-cps", "M1d-cp"), ("M1d-cp", "M1d"), ("M1d", "M1"), ("M1", "M0")]
    tables = []
    for years, keep in [("2021-2026", meetings > "2021"), ("2021-2024", meetings < "2025"), ("2025-2026", meetings > "2025")]:
        if keep.any():
            tables.append(compare(scores[keep], pairs)[0].assign(years=years))
    table = pd.concat(tables)
    table.to_csv(out / "comparisons_transcripts.csv", index=False)
    print(f"\nall words, transcript labels ({meetings.nunique()} meetings)\n{table.to_string(index=False)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", nargs="?", default="outputs/predictions.csv")
    parser.add_argument("--out", default="outputs")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(Path("config.yaml").read_text())

    predictions = pd.read_csv(args.predictions, dtype={"meeting": str})
    for label in ("answers", "opening"):
        part = predictions[predictions.label == label]
        if part.empty or not {"M1", "M2"} <= set(part.model):
            continue
        part = part.assign(score=log_score(part.p, part.settled))
        part = part.pivot(index=["meeting", "ticker"], columns="model", values="score")
        difference = (part["M2"] - part["M1"]).groupby("meeting").mean()
        print(f"{label} only: M2 - M1 = {difference.mean():+.4f}, better at {(difference > 0).sum()}/{len(difference)} meetings")
    transcripts = predictions[predictions.label == "transcripts"]
    if not transcripts.empty:
        score_transcripts(transcripts, out)
    predictions = predictions[predictions.label == "full"]
    quotes = pd.read_csv("data/quotes.csv")
    market = predictions[predictions.model == predictions.model.iloc[0]].drop(columns=["p", "model"])
    market = market.merge(quotes[["ticker", "before_release"]], on="ticker").dropna(subset=["before_release"])
    market = market.rename(columns={"before_release": "p"}).assign(model="market")
    predictions = pd.concat([predictions, market])
    predictions["score"] = log_score(predictions.p, predictions.settled)
    scores = predictions.pivot(index=["meeting", "ticker"], columns="model", values="score")

    splits = {"test": config["test_meetings"], "holdout": [config["holdout_meeting"]]}
    differences = {}
    for split, meetings in splits.items():
        selected = scores[scores.index.get_level_values("meeting").isin(meetings)]
        if selected.empty:
            continue
        means = selected.groupby("meeting").mean().mean().dropna().sort_values()
        means.round(4).to_csv(out / f"scores_{split}.csv", header=["mean_log_score"])
        print(f"\n{split}: mean log score\n{means.round(4).to_string()}")

        table, found = compare(selected, COMPARISONS)
        differences.update({(split, name): value for name, value in found.items()})
        table.to_csv(out / f"comparisons_{split}.csv", index=False)
        print(table.to_string(index=False))

    checks = Path(args.predictions).with_name("diagnostics.csv")
    if checks.exists():
        checks = pd.read_csv(checks).query("label == 'full'").dropna(subset=["observed"])
        checks["covered"] = checks.observed.between(checks.low, checks.high)
        for model, group in checks.groupby("model"):
            print(f"{model}: 90% predictive interval covers the observed count at {group.covered.sum()}/{len(group)} meetings")

    panel = pd.read_csv("data/panel.csv", dtype={"meeting": str})
    labels = pd.read_csv("data/contracts.csv", dtype={"meeting": str}).merge(panel, on=["meeting", "rule"])
    agree = ((labels.opening + labels.answers > 0) == labels.settled).sum()
    print(f"\ntranscript labels match Kalshi settlement on {agree}/{len(labels)} contracts")

    figure, axis = plt.subplots(figsize=(8, 4))
    for name in ["M2 - M1", "M3 - M2", "HMM - M2"]:
        if ("test", name) in differences:
            difference = differences["test", name]
            axis.plot(pd.to_datetime(difference.index), difference, "o-", label=name)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_ylabel("Difference in mean log score")
    axis.legend(frameon=False)
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(out / "figures.pdf")


if __name__ == "__main__":
    main()
