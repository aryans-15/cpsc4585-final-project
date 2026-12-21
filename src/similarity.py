"""word2vec similarity between each word and the closest thing the chair said at each conference.

Usage: python -m src.similarity GoogleNews-vectors-negative300.bin
"""
import re
import sys

import numpy as np
import pandas as pd

from src.download import download_meetings

TOKEN = re.compile(r"[A-Za-z]{2,}")
STOP_WORDS = {"of", "to", "and", "an", "the", "in", "on", "for", "at", "by"}
MAX_CHUNK = 3


def variants(word):
    return [word, word.lower(), word.capitalize(), word.upper()]


def read_vectors(path, needed):
    """Stream the binary word2vec file and keep the needed words, in file (frequency) order."""
    vectors = {}
    with open(path, "rb") as file:
        count, size = map(int, file.readline().split())
        for _ in range(count):
            word = bytearray()
            while (byte := file.read(1)) != b" ":
                if byte != b"\n":
                    word += byte
            vector = file.read(4 * size)
            word = word.decode(errors="ignore")
            if word in needed and word not in vectors:
                vectors[word] = np.frombuffer(vector, dtype=np.float32)
    return vectors


def unit(x):
    return x / (np.linalg.norm(x) + 1e-12)


def main(path):
    documents = download_meetings()[1]
    rules = sorted(pd.read_csv("data/contracts.csv").rule.unique())
    speech = {meeting: [TOKEN.findall(t) for t in opening + answers]
              for meeting, (_, opening, answers) in documents.items()}
    tokens = [word for turns in speech.values() for turn in turns for word in turn]
    tokens += [word for rule in rules for word in TOKEN.findall(rule)]
    vectors = read_vectors(path, {variant for word in set(tokens) for variant in variants(word)})
    rank = {word: i for i, word in enumerate(vectors)}

    def lookup(word):
        # the most frequent capitalisation, e.g. Unemployment -> unemployment but iran -> Iran
        found = [v for v in variants(word) if v in vectors]
        return min(found, key=rank.get) if found else None

    def phrase_vector(phrase):
        words = [lookup(w) for w in TOKEN.findall(phrase) if w.lower() not in STOP_WORDS]
        # skip phrases we only partly know, so "cryptocurrency reserve" never becomes "reserve"
        return unit(np.mean([vectors[w] for w in words], 0)) if words and all(words) else None

    targets = {rule: [v for term in rule.split("|") if (v := phrase_vector(term)) is not None] for rule in rules}
    rows = []
    for meeting, turns in speech.items():
        chunks = {}
        for turn in turns:
            for length in range(1, MAX_CHUNK + 1):
                for start in range(len(turn) - length + 1):
                    keys = tuple(k for w in turn[start:start + length] if (k := lookup(w)))
                    if keys:
                        chunks[keys] = None
        said = np.stack([unit(np.mean([vectors[k] for k in keys], 0)) for keys in chunks])
        for rule, alternatives in targets.items():
            if alternatives:
                rows.append((meeting, rule, (np.stack(alternatives) @ said.T).max()))
    pd.DataFrame(rows, columns=["meeting", "rule", "cosine"]).to_csv("data/similarity.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
