# Xetra two-step stock prediction
[![1. T7 Download (Initialization)](https://github.com/kleinnconrad/ml.prediction.stocks/actions/workflows/01_t7_download.yml/badge.svg?branch=main)](https://github.com/kleinnconrad/ml.prediction.stocks/actions/workflows/01_t7_download.yml)
[![2. Execute Pipeline (Step 1 & 2)](https://github.com/kleinnconrad/ml.prediction.stocks/actions/workflows/02_run_pipeline.yml/badge.svg?branch=main)](https://github.com/kleinnconrad/ml.prediction.stocks/actions/workflows/02_run_pipeline.yml)
[![CI](https://github.com/kleinnconrad/ml.prediction.stocks/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/kleinnconrad/ml.prediction.stocks/actions/workflows/ci.yml)
![Fundamentals Last Updated](https://img.shields.io/badge/Fundamentals_Last_Updated-2026--12--18-blue)

Every night this project ranks about 400 German stocks listed on Xetra by how likely each one is to gain at least 10% over the next six months. The top 10% of that ranking are then checked against their latest financial statements. A stock that passes both steps is a buy candidate (`UP_FINAL_BUY`).

[Dashboard](https://kleinnconrad.github.io/ml.prediction.stocks/) | [Full documentation](docs/DOCUMENTATION.md) | [Changelog](CHANGELOG.md)

## Table of Contents
- [Current buy candidates](#current-buy-candidates)
- [How it works](#how-it-works)
- [How good is the model?](#how-good-is-the-model)
- [Running it](#running-it)
- [Repository layout](#repository-layout)
- [Claude skills](#claude-skills)
- [Further reading](#further-reading)

## Current buy candidates

<!-- BEGIN GENERATED: buy-candidates -->
16 stocks out of 359 ranked passed both steps in the run of 2026-12-22 on the closing prices of 2026-12-21.

| Step 1 rank | Company | Ticker | Close (EUR) | Step 2 rules met |
|---:|---|---|---:|---|
| 2 | INFINEON TECH.AG NA O.N. | IFX.DE | 50.00 | 8 of 10 |
| 3 | JENOPTIK AG NA O.N. | JEN.DE | 37.44 | 9 of 10 |
| 4 | SMA SOLAR TECHNOL.AG | S92.DE | 55.20 | 9 of 9 |
| 5 | AIXTRON SE NA O.N. | AIXA.DE | 31.93 | 6 of 6 |
| 10 | DRAEGERWERK VZO O.N. | DRW3.DE | 124.00 | 9 of 10 |
| 13 | NAGARRO SE NA O.N. | NA9.DE | 78.30 | 7 of 10 |
| 14 | GFT TECHNOLOGIES SE | GFT.DE | 27.00 | 8 of 9 |
| 15 | NORDEX SE O.N. | NDX1.DE | 39.22 | 9 of 10 |
| 18 | BASLER AG O.N. | BSL.DE | 24.05 | 9 of 10 |
| 22 | SIEMENS ENERGY AG NA O.N. | ENR.DE | 131.04 | 9 of 10 |
| 23 | REDCARE PHARMACY INH. | RDC.DE | 62.15 | 9 of 10 |
| 26 | HENSOLDT AG INH O.N. | HAG.DE | 90.16 | 9 of 10 |
| 27 | SCHOTT PHARMA INH O.N. | 1SXP.DE | 21.30 | 7 of 9 |
| 33 | IONOS GROUP SE NA O.N. | IOS.DE | 37.74 | 7 of 10 |
| 34 | PVA TEPLA AG O.N. | TPE.DE | 26.68 | 8 of 9 |
| 35 | SAP SE O.N. | SAP.DE | 187.20 | 7 of 10 |

1 more at or below EUR 10 is left out, as on the dashboard. Step 2 read the financial statements cached on 2026-12-18.
<!-- END GENERATED: buy-candidates -->

The nightly pipeline run rewrites this table. The rank is the stock's position in the Step 1 ranking of that day. The list is the output of a statistical model and not investment advice.

## How it works

| Stage | What happens | Runs |
|---|---|---|
| Universe | Common stocks of German issuers on Xetra, taken from the instrument list of Deutsche Börse. There is no liquidity filter. | Weekly |
| Step 1: ranking | One logistic regression for all stocks, fed with 10 price and volume features. Each feature enters as the stock's rank among all stocks of the same day, so the model compares stocks with each other and does not forecast the market. The top 10% are `UP`. | Daily |
| Model gate | The walk-forward validation is redone on every run. If it shows no ranking skill, no stock is `UP` that day. | Daily |
| Step 2: fundamentals | Ten rules on the latest financial statement against the same period a year earlier: growth, profit, cash flow, liquidity, debt and return on equity. A stock needs 7 of 10, scaled down when a rule cannot be applied to the company. | Daily |
| Variable review | Tests whether another feature set would rank the stocks better. It opens a pull request only if a fixed switch rule holds. | Quarterly |

A stock counts as a gain if its close 126 trading days later is at least 10% above the close of the scoring day. All parameters are in `config/settings.yaml`.

## How good is the model?

<!-- BEGIN GENERATED: model-metrics -->
![Share of stocks per score group that gained at least 10% within 126 trading days](docs/charts/lift_hit_rate.svg)

The stocks of every test date are split into 10 groups of equal size by their model score. In the top group, 40.0% of the stocks gained at least 10% within 126 trading days. In the bottom group it was 24.7%, and among all ranked stocks 32.5% (the dashed line). The axis starts at 20%, not at zero, to make the differences between the groups visible.

![Mean return per score group over the next 126 trading days](docs/charts/lift_mean_return.svg)

The mean return over those 126 trading days was 10.0% in the top group, 1.6% in the bottom group and 3.9% for all ranked stocks. Without 2020, the best year of the top group, its mean return was 5.7%, against 0.6% for all ranked stocks.

Measured out of sample on 89 month-ends from 2019 to 2026. AUC of the ranking: 0.562 (95% interval 0.545 to 0.576). Model gate: passed. Recomputed in the run of 2026-12-22.
<!-- END GENERATED: model-metrics -->

The nightly pipeline run redraws the charts and rewrites the numbers as well. If the model had no skill, all bars would end at the dashed line; an AUC of 0.5 says the same. The edge is small, it was measured on past data, and in a single year the top group can do worse than the average stock.

## Running it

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

## Repository layout

| Folder | Content |
|---|---|
| `.claude/` | Settings and tooling for Claude Code sessions. |
| `.github/` | GitHub Actions workflows and the Dependabot configuration. |
| `config/` | Parameters (`settings.yaml`), their loader and the Step 2 line items. |
| `dashboard/` | HTML, JS and CSS of the dashboard on GitHub Pages. |
| `data/` | `raw/` (Xetra instrument list, fundamentals cache), `state/` (ticker lists passed between steps) and `processed/` (batch report, buy list, history, uplift report, variable reviews). |
| `docs/` | The full documentation (`DOCUMENTATION.md`), the charts shown below (`charts/`) and a SQL reference of the feature engineering. |
| `logs/` | Log files of local runs (not committed). |
| `outputs/` | Per-ticker payloads and diagnostics of a run (not committed). |
| `scripts/` | Entry points of the GitHub Actions jobs and maintenance scripts. |
| `src/` | Core logic: `ingestion/`, `processing/`, `modeling/` and `orchestration/`. See [src/README.md](src/README.md). |
| `tests/` | Offline unit tests (pytest) on synthetic data. |

## Claude skills

The validation method of this project is also available as an agent skill for Claude, with this project as a case study. It is part of the plugin `kleinnconrad-statistical-modeling` in the repository [utilities.skills](https://github.com/kleinnconrad/utilities.skills):

- [`building-logistic-regression-models`](https://github.com/kleinnconrad/utilities.skills/tree/main/plugins/kleinnconrad-statistical-modeling/skills/building-logistic-regression-models): data and leakage audit, validation on later periods, uplift chart, calibration, cutoff and report

The plugin can be installed in two ways. Use only one of them, because both editions have the same name:

- **Claude plugin directory:** open [kleinnconrad-statistical-modeling](https://claude.ai/customize/plugins/id/6b5ce2f2-50b6-41e7-9982-7ba6ff302286%40anthropic-plugin-directory?via=directory), sign in with a Claude account and select **Add**. This text edition contains no scripts.
- **`marketplace.json` of the repository:** full edition with the Python scripts. Enter in a Claude Code session:

```
/plugin marketplace add kleinnconrad/utilities.skills
/plugin install kleinnconrad-statistical-modeling@kleinnconrad
```

## Further reading

The details are in [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md):

- [How the engine works](docs/DOCUMENTATION.md#how-the-engine-works): both steps, the validation and the model gate in full
- [Why one pooled model](docs/DOCUMENTATION.md#paradigm-change-in-300-from-per-stock-models-to-one-pooled-model): the design change of release 3.0.0 and the tests behind it
- [The variable set](docs/DOCUMENTATION.md#the-variable-set) and the [quarterly variable review](docs/DOCUMENTATION.md#quarterly-variable-review)
- [Execution guide](docs/DOCUMENTATION.md#execution-guide), [configuration](docs/DOCUMENTATION.md#configuration) and [outputs](docs/DOCUMENTATION.md#outputs--diagnostics)
- [Testing](docs/DOCUMENTATION.md#testing), [dependencies](docs/DOCUMENTATION.md#dependency-management) and [releases](docs/DOCUMENTATION.md#release-management)

To hedge a portfolio built from the buy candidates, see the companion repository [ml.prediction.depothedging](https://github.com/kleinnconrad/ml.prediction.depothedging).

Copyright (c) 2026 Conrad Kleinn. All rights reserved.
