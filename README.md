# Xetra Two-Step Stock Prediction
[![1. T7 Download (Initialization)](https://github.com/kleinnconrad/ml.prediction.stocks/actions/workflows/01_t7_download.yml/badge.svg?branch=main)](https://github.com/kleinnconrad/ml.prediction.stocks/actions/workflows/01_t7_download.yml)
[![2. Execute Pipeline (Step 1 & 2)](https://github.com/kleinnconrad/ml.prediction.stocks/actions/workflows/02_run_pipeline.yml/badge.svg?branch=main)](https://github.com/kleinnconrad/ml.prediction.stocks/actions/workflows/02_run_pipeline.yml)
[![CI](https://github.com/kleinnconrad/ml.prediction.stocks/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/kleinnconrad/ml.prediction.stocks/actions/workflows/ci.yml)
![Fundamentals Last Updated](https://img.shields.io/badge/Fundamentals_Last_Updated-2026--11--24-blue)

Every night this project ranks about 400 German stocks listed on Xetra by how likely each one is to gain at least 10% over the next six months. The top 10% of that ranking are then checked against their latest financial statements. A stock that passes both steps is a buy candidate (`UP_FINAL_BUY`).

[Dashboard](https://kleinnconrad.github.io/ml.prediction.stocks/) | [Full documentation](docs/DOCUMENTATION.md) | [Changelog](CHANGELOG.md)

## Table of Contents
- [Current Buy Candidates](#current-buy-candidates)
- [How It Works](#how-it-works)
- [How Good Is the Model](#how-good-is-the-model)
- [Running It](#running-it)
- [Repository Layout](#repository-layout)
- [Further Reading](#further-reading)

## Current Buy Candidates

<!-- BEGIN GENERATED: buy-candidates -->
13 stocks out of 359 ranked passed both steps in the run of 2026-12-11 on the closing prices of 2026-12-10.

| Step 1 rank | Company | Ticker | Close (EUR) | Step 2 rules met |
|---:|---|---|---:|---|
| 4 | AIXTRON SE NA O.N. | AIXA.DE | 28.45 | 6 of 6 |
| 5 | JENOPTIK AG NA O.N. | JEN.DE | 35.68 | 9 of 10 |
| 7 | REDCARE PHARMACY INH. | RDC.DE | 64.10 | 9 of 10 |
| 9 | SMA SOLAR TECHNOL.AG | S92.DE | 49.88 | 9 of 9 |
| 11 | GFT TECHNOLOGIES SE | GFT.DE | 25.00 | 8 of 9 |
| 12 | DRAEGERWERK VZO O.N. | DRW3.DE | 126.00 | 9 of 10 |
| 16 | HENSOLDT AG INH O.N. | HAG.DE | 94.52 | 9 of 10 |
| 17 | NORDEX SE O.N. | NDX1.DE | 38.84 | 9 of 10 |
| 22 | BASLER AG O.N. | BSL.DE | 22.70 | 9 of 10 |
| 24 | SIEMENS ENERGY AG NA O.N. | ENR.DE | 125.34 | 9 of 10 |
| 26 | NAGARRO SE NA O.N. | NA9.DE | 78.00 | 7 of 10 |
| 31 | SAP SE O.N. | SAP.DE | 186.60 | 7 of 10 |
| 34 | IONOS GROUP SE NA O.N. | IOS.DE | 36.14 | 7 of 10 |

1 more at or below EUR 10 is left out, as on the dashboard. Step 2 read the financial statements cached on 2026-11-24.
<!-- END GENERATED: buy-candidates -->

The nightly pipeline run rewrites this table. The rank is the stock's position in the Step 1 ranking of that day. The list is the output of a statistical model and not investment advice.

## How It Works

| Stage | What happens | Runs |
|---|---|---|
| Universe | Common stocks of German issuers on Xetra, taken from the instrument list of Deutsche Börse. There is no liquidity filter. | Weekly |
| Step 1: ranking | One logistic regression for all stocks, fed with 10 price and volume features. Each feature enters as the stock's rank among all stocks of the same day, so the model compares stocks with each other and does not forecast the market. The top 10% are `UP`. | Daily |
| Model gate | The walk-forward validation is redone on every run. If it shows no ranking skill, no stock is `UP` that day. | Daily |
| Step 2: fundamentals | Ten rules on the latest financial statement against the same period a year earlier: growth, profit, cash flow, liquidity, debt and return on equity. A stock needs 7 of 10, scaled down when a rule cannot be applied to the company. | Daily |
| Variable review | Tests whether another feature set would rank the stocks better. It opens a pull request only if a fixed switch rule holds. | Quarterly |

A stock counts as a gain if its close 126 trading days later is at least 10% above the close of the scoring day. All parameters are in `config/settings.yaml`.

## How Good Is the Model

<!-- BEGIN GENERATED: model-metrics -->
```mermaid
---
config:
  themeVariables:
    xyChart:
      plotColorPalette: "#4c78a8, #f58518"
---
xychart-beta
    title "Stocks that gained at least 10% within 126 trading days, by score group"
    x-axis "Score group (1 = top 10% of the daily ranking, 10 = bottom 10%)" ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]
    y-axis "Share of the group (%)" 20 --> 45
    bar [40.0, 37.4, 35.7, 34.4, 33.1, 31.7, 30.3, 28.6, 29.7, 24.7]
    line [32.5, 32.5, 32.5, 32.5, 32.5, 32.5, 32.5, 32.5, 32.5, 32.5]
```

The stocks of every test date are split into 10 groups of equal size by their model score. In the top group, 40.0% of the stocks gained at least 10% within 126 trading days. In the bottom group it was 24.7%, and among all ranked stocks 32.5% (the line). The axis starts at 20%, not at zero, to make the differences between the groups visible.

```mermaid
---
config:
  themeVariables:
    xyChart:
      plotColorPalette: "#4c78a8, #f58518"
---
xychart-beta
    title "Mean return over the next 126 trading days, by score group"
    x-axis "Score group (1 = top 10% of the daily ranking, 10 = bottom 10%)" ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]
    y-axis "Mean return (%)" 0 --> 12
    bar [10.0, 6.6, 5.4, 4.0, 2.8, 2.4, 1.7, 0.9, 3.3, 1.6]
    line [3.9, 3.9, 3.9, 3.9, 3.9, 3.9, 3.9, 3.9, 3.9, 3.9]
```

The mean return over those 126 trading days was 10.0% in the top group, 1.6% in the bottom group and 3.9% for all ranked stocks (the line).

Measured out of sample on 89 month-ends from 2019 to 2026. AUC of the ranking: 0.562 (95% interval 0.545 to 0.576). Model gate: passed. Recomputed in the run of 2026-12-11.
<!-- END GENERATED: model-metrics -->

The nightly pipeline run rewrites the chart and the numbers as well. If the model had no skill, all bars would end at the line; an AUC of 0.5 says the same. The edge is small, it was measured on past data, and in a single year the top group can do worse than the average stock.

## Running It

```bash
uv sync
uv run python src/main.py                    # full batch: universe, Step 1, Step 2, report
uv run python src/main.py --ticker SAP.DE    # rank the universe, export one stock
uv run pytest                                # offline unit tests
```

The scheduled runs happen in GitHub Actions. Yahoo Finance blocks requests from GitHub's servers, so the financial statements are fetched from a local machine once a month and committed:

```bash
uv run python scripts/update_fundamentals.py
```

The badge at the top shows the date of the last refresh.

## Repository Layout

| Folder | Content |
|---|---|
| `.claude/` | Settings and tooling for Claude Code sessions. |
| `.devcontainer/` | Devcontainer configuration (Python 3.12, uv). |
| `.github/` | GitHub Actions workflows and the Dependabot configuration. |
| `config/` | Parameters (`settings.yaml`), their loader and the Step 2 line items. |
| `dashboard/` | HTML, JS and CSS of the dashboard on GitHub Pages. |
| `data/` | `raw/` (Xetra instrument list, fundamentals cache), `state/` (ticker lists passed between steps) and `processed/` (batch report, buy list, history, uplift report, variable reviews). |
| `docs/` | The full documentation (`DOCUMENTATION.md`) and a SQL reference of the feature engineering. |
| `logs/` | Log files of local runs (not committed). |
| `outputs/` | Per-ticker payloads and diagnostics of a run (not committed). |
| `scripts/` | Entry points of the GitHub Actions jobs and maintenance scripts. |
| `src/` | Core logic: `ingestion/`, `processing/`, `modeling/` and `orchestration/`. See [src/README.md](src/README.md). |
| `tests/` | Offline unit tests (pytest) on synthetic data. |

## Further Reading

The details are in [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md):

- [How the engine works](docs/DOCUMENTATION.md#how-the-engine-works): both steps, the validation and the model gate in full
- [Why one pooled model](docs/DOCUMENTATION.md#paradigm-change-in-300-from-per-stock-models-to-one-pooled-model): the design change of release 3.0.0 and the tests behind it
- [The variable set](docs/DOCUMENTATION.md#the-variable-set) and the [quarterly variable review](docs/DOCUMENTATION.md#quarterly-variable-review)
- [Execution guide](docs/DOCUMENTATION.md#execution-guide), [configuration](docs/DOCUMENTATION.md#configuration) and [outputs](docs/DOCUMENTATION.md#outputs--diagnostics)
- [Testing](docs/DOCUMENTATION.md#testing), [dependencies](docs/DOCUMENTATION.md#dependency-management) and [releases](docs/DOCUMENTATION.md#release-management)

To hedge a portfolio built from the buy candidates, see the companion repository [ml.prediction.depothedging](https://github.com/kleinnconrad/ml.prediction.depothedging).

Copyright (c) 2026 Conrad Kleinn. All rights reserved.
