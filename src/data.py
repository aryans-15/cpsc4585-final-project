import json

import numpy as np
import pandas as pd


class Data:
    def __init__(self, label="full"):
        # "transcripts" forecasts every word at every meeting, listed on Kalshi or not
        self.label = label
        meetings = pd.read_csv("data/meetings.csv", dtype={"meeting": str})
        panel = pd.read_csv("data/panel.csv", dtype={"meeting": str})
        self.contracts = pd.read_csv("data/contracts.csv", dtype={"meeting": str})
        self.meetings = list(meetings.meeting)
        self.release = dict(zip(meetings.meeting, meetings.release_utc))
        self.chair = (meetings.chair == "Warsh").to_numpy(float)
        # meetings with a Summary of Economic Projections
        self.projections = np.array([float(m[4:6] in ("03", "06", "09", "12")) for m in self.meetings])

        self.rules = sorted(self.contracts.rule.unique())
        self.first_listed = self.contracts.groupby("rule").meeting.min().map(self.meetings.index).to_dict()
        if label == "transcripts":
            self.first_listed = dict.fromkeys(self.rules, 0)
        parts = {"opening": ["opening"], "answers": ["answers"]}.get(label, ["opening", "answers"])
        panel["count"] = panel[parts].sum(axis=1)
        counts = panel.pivot(index="meeting", columns="rule", values="count").loc[self.meetings, self.rules]
        statement = panel.pivot(index="meeting", columns="rule", values="statement").loc[self.meetings, self.rules]
        self.said = (counts > 0).to_numpy(float)
        self.counts = np.log1p(counts.to_numpy(float))
        self.statement = statement.to_numpy(float)
        similarity = pd.read_csv("data/similarity.csv", dtype={"meeting": str})
        similarity = similarity.pivot(index="meeting", columns="rule", values="cosine")
        self.cosine = similarity.reindex(index=self.meetings, columns=self.rules).to_numpy(float)
        with open("data/topics.json") as file:
            topics = json.load(file)
        self.topic = {rule: name for name, rules in topics.items() for rule in rules}

    def vocabulary(self, t):
        return [rule for rule in self.rules if self.first_listed[rule] <= t]

    def features(self, m, vocabulary):
        columns = [self.rules.index(rule) for rule in vocabulary]
        peers = []
        for rule in vocabulary:
            related = [
                other for other in vocabulary
                if other != rule and rule in self.topic and self.topic.get(other) == self.topic[rule]
                and not set(rule.split("|")) & set(other.split("|"))
            ]
            indices = [self.rules.index(other) for other in related]
            peers.append(self.said[m - 1, indices].mean() if related else np.nan)
        return {
            "chair": np.full(len(columns), self.chair[m]),
            "said_last": self.said[m - 1, columns],
            "statement_last": self.statement[m - 1, columns],
            "statement": self.statement[m, columns],
            "peers": np.array(peers),
        }

    def training_rows(self, t):
        vocabulary = self.vocabulary(t)
        rows = []
        for m in range(1, t):
            columns = [self.rules.index(rule) for rule in vocabulary]
            frame = pd.DataFrame(self.features(m, vocabulary))
            rows.append(frame.assign(y=self.said[m, columns], w=np.arange(len(vocabulary)), m=m))
        return vocabulary, pd.concat(rows, ignore_index=True)

    def history(self, source, vocabulary, words, meetings, length):
        # row i, column j holds the word's value j+1 meetings before meetings[i]
        columns = np.array([self.rules.index(rule) for rule in vocabulary])[words]
        lags = meetings[:, None] - np.arange(1, length + 1)[None, :]
        values = {"said": self.said, "counts": self.counts, "cosine": self.cosine}[source]
        return np.where(lags >= 0, values[np.maximum(lags, 0), columns[:, None]], np.nan)

    def targets(self, t):
        meeting = self.meetings[t]
        if self.label == "transcripts":
            said = self.said[t].astype(int)
            return pd.DataFrame({"meeting": meeting, "ticker": self.rules, "rule": self.rules, "settled": said})
        contracts = self.contracts[self.contracts.meeting == meeting]
        opened = pd.to_datetime(contracts.open_time, utc=True, format="ISO8601")
        return contracts[opened < pd.Timestamp(self.release[meeting])]
