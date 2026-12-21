# Forecasting the Fed Chair's Words

This repository contains code for a project that forecasts whether the Federal Reserve chair will say particular words in an FOMC press conference, as listed in Kalshi's `KXFEDMENTION` contracts. We mainly test whether reading new policy statements improves hierarchical Bayesian forecasts beyond word histories, and whether dependence across words and meetings helps. As an extension, we also try models with a decaying mention history, test whether giving partial credit for similar language helps, and compare our forecasts against market prices.

## Installation

This project uses Python 3.12. Run:

```bash
pip install -r requirements.txt
```

## Running the experiments

To test the pipeline on one meeting with a very short sampler, run:

```bash
python run.py --smoke
```

To reproduce our experiments, run the following commands:

```bash
python run.py
python run.py --label answers --models M0 M1 M2
python run.py --label opening --models M0 M1 M2
python run.py --label transcripts
python run.py effect
python report.py
```

The data we used is in `data/`. To download it again from Kalshi and the Federal Reserve, run `python run.py download`. This should take about five minutes. Note that a full run can take several hours on a laptop CPU, so our script skips saved forecasts.

## Code structure

| File | Description |
| --- | --- |
| `run.py` | Main script |
| `config.yaml` | Model definitions and experiment settings |
| `src/download.py` | Data collection and preprocessing |
| `src/parse.py` | Transcript parsing and word matching |
| `src/data.py` | Features and history |
| `src/models.py` | Hierarchical logistic regression models |
| `src/hmm.py` | Hidden Markov model |
| `src/similarity.py` | word2vec similarities |
| `report.py` | Score tables and figure |

## Results

New results are saved in `outputs/`. We include the predictions from our runs in `results/`, and `python report.py results/predictions.csv` turns them into tables and a figure.

## Reproducibility

We fix our random seeds. Each forecast uses its meeting date as the seed, with the year removed (e.g., `261209` becomes `61209`), and `python run.py effect` uses seed 2026.

## Acknowledgments

This project was done as part of the <i>Probabilistic Programming</i> (CPSC 4585) course at Yale University, taught by Professor Alex Lew. We thank him for his valuable feedback on this work.
