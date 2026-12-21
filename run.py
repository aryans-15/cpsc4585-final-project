import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src import hmm, models
from src.data import Data
from src.download import download


def forecast(model, data, t, config):
    meeting = data.meetings[t]
    seed = int(meeting[2:]) % 100000
    vocabulary, train = data.training_rows(t)
    train = train.dropna(subset=["y", "said_last", "statement_last", "statement"])
    contracts = data.targets(t)
    words = np.array([vocabulary.index(rule) for rule in contracts.rule])
    test = {name: values[words] for name, values in data.features(t, vocabulary).items()}

    check, simulated = {}, None
    if model == "M0":
        history = data.said[:t, [data.rules.index(rule) for rule in contracts.rule]]
        p = (history.sum(0) + 1) / (t + 2)
    elif model == "HMM":
        draws, simulated, check = hmm.fit_predict(train, len(vocabulary), test, words, config, seed)
        p = draws.mean(0)
    else:
        spec = config["models"][model]
        draws, check = models.fit_predict(spec, data, train, vocabulary, test, words, t, config, seed)
        p = draws.mean(0)
        if model == "M2":
            draws = draws[::6]
            simulated = np.random.default_rng(seed).random(draws.shape) < draws

    if simulated is not None:
        low, high = np.percentile(simulated.sum(1), [5, 95])
        check.update(low=low, high=high, observed=int(contracts.settled.sum()))

    settled = contracts.settled.to_numpy()
    if data.label in ("opening", "answers"):
        settled = data.said[t, [data.rules.index(rule) for rule in contracts.rule]]
    rows = contracts[["meeting", "ticker", "rule"]].assign(label=data.label, model=model, p=p, settled=settled)
    return rows, {"meeting": meeting, "label": data.label, "model": model, **check}


def append(frame, path):
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def descriptive_fit(config, out):
    """How much does a statement mention raise the M2 probability, fitted on every conference?"""
    data = Data()
    t = data.meetings.index(config["holdout_meeting"])
    vocabulary, train = data.training_rows(t)
    train = train.dropna(subset=["y", "said_last", "statement_last", "statement"])
    matched = train[train.statement == 1]
    effect = 0
    for value in (1, 0):
        test = {name: matched[name].to_numpy() for name in config["models"]["M2"]["features"]}
        test["statement"] = np.full(len(matched), value)
        draws, _ = models.fit_predict(
            config["models"]["M2"], data, train, vocabulary, test, matched.w.to_numpy(), t, config, seed=2026
        )
        effect = draws.mean(1) - effect if value == 1 else effect - draws.mean(1)
    low, median, high = np.percentile(effect, [5, 50, 95])
    result = {"matched_rows": len(matched), "rows": len(train), "median": median, "low": low, "high": high}
    out.mkdir(parents=True, exist_ok=True)
    (out / "statement_effect.json").write_text(json.dumps(result, indent=1) + "\n")
    print(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", nargs="?", default="fit", choices=["download", "fit", "effect"])
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--meetings", nargs="+")
    parser.add_argument("--label", default="full", choices=["full", "opening", "answers", "transcripts"])
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(Path("config.yaml").read_text())
    if args.stage == "download":
        download()
        return
    if args.stage == "effect":
        descriptive_fit(config, Path(args.out))
        return

    names = args.models or ["M0", *config["models"], "HMM"]
    meetings = args.meetings or [*config["test_meetings"], config["holdout_meeting"]]
    out = Path(args.out)
    data = Data(args.label)
    if args.label == "transcripts":
        start, end = config["transcript_meetings"]
        names = args.models or config["transcript_models"]
        meetings = args.meetings or [m for m in data.meetings if start <= m <= end]
    if args.smoke:
        for sampler in ("sampler", "hmm_sampler"):
            config[sampler].update(chains=2, tune=100, draws=100)
        meetings = meetings[:1]
        out = Path("outputs/smoke")
    out.mkdir(parents=True, exist_ok=True)

    predictions = out / "predictions.csv"
    done = set()
    if predictions.exists():
        saved = pd.read_csv(predictions, dtype={"meeting": str})
        done = set(zip(saved.meeting, saved.label, saved.model))

    for meeting in meetings:
        for model in names:
            if (meeting, args.label, model) in done:
                continue
            rows, check = forecast(model, data, data.meetings.index(meeting), config)
            append(rows, predictions)
            columns = ["meeting", "label", "model", "rhat", "divergences", "low", "high", "observed"]
            append(pd.DataFrame([check], columns=columns), out / "diagnostics.csv")
            print(meeting, model, {k: v for k, v in check.items() if k in ("rhat", "divergences")}, flush=True)


if __name__ == "__main__":
    main()
