# Does Hull and White's minimum-variance delta hedge SPX options better? A model validation, 2011–2023

**Verdict: inconclusive on the pre-specified 2020 test.** The correction usually reduced hedging error over 2011–2023, but its advantage faded in 2022–2023. An exploratory single-constant correction achieved similar annual Gains to the three-coefficient model; the study did not establish equivalence.

The Black–Scholes delta treats volatility as fixed, although implied volatility, the volatility consistent with an option's price, tends to rise when the index falls. Hull and White's (2017) minimum-variance delta adds the expected volatility response to an index move, fitted by monthly regressions on past prices. This project tests it on SPX options, using the index change as a frictionless proxy for the hedge (in practice, a dealer could use index futures). It is compared with two pre-specified scaling rules from Ruf and Wang (2022), a fixed 0.9·δ for calls and 1.1·δ for puts and a fitted a·δ, and with exploratory challengers, chief among them a single fitted constant in place of Hull and White's three coefficients. The normalized Gain of a hedge rule is the fraction of the Black–Scholes delta's squared hedging error that it removes on identical option pairs, after dividing each error by the day-one index level.

- **The 2020 test.** The pre-specified SPX 2020 test is inconclusive. On 1.06 million option pairs, the minimum-variance delta removed 18.5% of the Black–Scholes delta's normalized squared one-day hedging error for calls and 12.0% for puts (22.2% and 19.0% in squared dollars per contract). But the March 2020 crash concentrated the error in a few sessions: the 95% intervals, about −0.36 to +0.46 for calls and −0.45 to +0.46 for puts, admit substantial gains and losses, and the plan had no advance power calculation. Weighting each month equally, the mean monthly Gain is only 0.006 for calls and 0.003 for puts. The verdict rule was committed before any 2020 hedging outcome was computed, and all 11 pre-specified robustness variants keep the verdict, though wide intervals limit what that agreement establishes.
- **Across years.** With monthly refits on the preceding 12 months, the median yearly normalized Gain is 15.1% for calls and 12.0% for puts over 2011–2023, and 12.4% and 10.0% over 2015–2023, the span common to all fitting windows. Gains are near zero or negative in 2022–2023, coinciding with a weaker response of implied volatility to index moves.
- **Challengers.** Against the two pre-specified scaling rules, the minimum-variance delta's pointwise intervals lie above zero in 14 (fixed) and 12 (fitted) of 26 call-or-put years; the fixed 0.9/1.1 scaling has similar medians over 2015–2023 but larger losses in 2022–2023. An exploratory single fitted constant tracks the three-coefficient correction closely. The tested machine-learning corrections add little, and two using market features fail badly in the crash.

![Yearly normalized Gain of the minimum-variance delta over the Black–Scholes delta, SPX, 2011–2023](results/figures/summary_yearly_gain.png)

*Yearly normalized Gain of the minimum-variance delta over the Black–Scholes delta, SPX, 2011–2023, calls and puts, with 12-, 36- and 60-month fits and 95% session-block bootstrap intervals. Grey marks years whose hedging outcomes the project had not previously used (2011–2013 and 2021–2023). Orange marks the pre-specified 2020 test.*

## Read the study

Read the [executive summary](EXECUTIVE_SUMMARY.md) for the findings and the validation conclusion. [Notebook 00](notebooks/00_the_story.ipynb) develops the argument and recomputes the principal results from the committed tables. The remaining notebooks document each step.

| Notebook | What it shows | Story section |
|---|---|---|
| [00 The story](notebooks/00_the_story.ipynb) | The whole argument, with the principal results computed in place | All |
| [01 Audit and attrition](notebooks/01_audit_and_attrition.ipynb) | Which option-days enter, the vendor's volume coding, attrition, the sample's composition | 2 |
| [02 Forwards, implied volatilities, Greeks](notebooks/02_forwards_iv_greeks.ipynb) | Forwards and discount factors from put–call parity, implied volatilities, the options-implied index level; the test suite | 2, 3, 6 |
| [03 The rehearsal](notebooks/03_rehearsal_2019.ipynb) | The rehearsal on 2018–2019 and the dry run on 2019, before 2020 was opened; the model's form; why intervals resample sessions | 3, 4.4, 6 |
| [04 The 2020 test](notebooks/04_results_2020.ipynb) | The verdict, its concentration in March 2020, the month-by-month path, the coefficients after the crash | 4.1, 6 |
| [05 Breakdown and sensitivities](notebooks/05_breakdown_and_sensitivities.ipynb) | Every robustness variant, where the error comes from, the theta check, the boosted learner's failure | 4.1, 4.3, 5, 6 |
| [06 The walk-forward](notebooks/06_walkforward_2011_2023.ipynb) | The yearly Gains over 2011–2023, against Black–Scholes and the scaling rules; the spot–volatility slope | 4.2, 4.3, 5, 6 |
| [07 SPY](notebooks/07_spy_replication.ipynb) | A full replication on SPY's American options | 4.2, 6 |
| [08 More rules, short-dated options](notebooks/08_more_rules_and_short_dated.ipynb) | Polynomial degrees 0–8, a validated degree, the LightGBM corrections decomposed; options under 14 days | 4.3, 4.4, 4.5, 6 |
| [09 Stress, stability, interpretation](notebooks/09_stress_stability_and_interpretation.ipynb) | Stress episodes, parameter stability, the maturity scaling, the level and shape of the correction, the published Gains | 4.2, 4.4, 4.5, 5, 6 |
| [10 Books, starvation, held positions](notebooks/10_books_starvation_held_positions.ipynb) | Hedging a book, holding a position 5 or 10 days, fitting on less data | 4.5, 5, 6 |
| [11 Stocks and ETFs](notebooks/11_single_stocks_and_etfs.ipynb) | AAPL, NVDA, TSLA, QQQ and SLV under the same protocol | 4.5, 6 |

The story sections are those of the executive summary and notebook 00: 2 data, 3 methodology, 4.1–4.5 findings, 5 financial interpretation, 6 assumptions, limitations and failure modes, 7 validation conclusion.

## In brief

**Data.** OptionsDX end-of-day quotes for SPX and SPY, 2010–2023, and for AAPL, NVDA, TSLA, QQQ and SLV, 2016–2023. A pair is one contract at consecutive NYSE closes: 1.06 million pairs in SPX 2020, and about 7.6 million over 2011–2023. The sample requires at least 14 days to expiry and an absolute delta of 0.05–0.95 (Hull and White's filters), and trading on day one (Ruf and Wang's). The audit found blank volumes on heavily traded days, discrepancies consistent with asynchronous option and index quotes, shifted expiry stamps in April 2019, and missing sessions; the handling rules are in `DATA.md` and notebook 01.

**Beyond finance.** Three things here carry over to any data-science problem:
- **A data audit.** Across 25 million SPX and SPY vendor rows, the audit found that a blank volume can mean heavy trading, not none, and it identified shifted expiry stamps, missing sessions and quote-timing discrepancies.
- **Chronological validation.** Each monthly fit uses only pairs that end before the test month, and a year ledger records when each year's outcomes were first seen. The SPX walk-forward covers about 7.6 million pairs.
- **A model outside its training range.** In March 2020 the crash took two LightGBM corrections' market features outside their training range. With hyperparameters tuned on 2019, their squared hedging errors for puts over the full year were 9.0 and 10.7 times Black–Scholes'.

**Method.** For a hedge ratio h, the normalized error is e = (Δf − h·ΔS)/S, where Δf is the option's mid-price change, ΔS the index's change and S the day-one index level; the Gain compares sums of squared errors on identical pairs. Monthly fits use trailing 12-month windows, with 36- and 60-month alternatives. Each fit hedges only the following month, and training pairs must end before the test month starts. The full specification is [`analysis_plan.md`](analysis_plan.md). It was reviewed jointly by two AI models, Claude and GPT-6 Astra, and committed (77b030e) before any hedging outcome was computed; its timestamps are the project's own Git commits, not an independent registration. Every later change is logged and dated in its §15. Before 2020 was opened, a rehearsal on 2018–2019 and a dry run of the test script on 2019 checked the code and the model's form. The walk-forward repeats the protocol over 2011–2023. The project had not used hedging outcomes from 2011–2013 or 2021–2023 before the walk-forward; only 2021–2023 also fall after both published studies' samples. Intervals come from a circular block bootstrap of sessions, because every option on a day shares that day's index move; yearly intervals are pointwise and not adjusted for multiple comparisons. The original plan included the walk-forward, a polynomial-degree check in the rehearsal and a boosted challenger; the fuller polynomial and LightGBM comparisons (§§16.7–16.8) were committed before their own runs, after earlier 2020 results were available, and the plan's log records those results as seen. These and the other extensions are exploratory.

**Limitations.** There is one confirmatory year, and it contains a crash; the other analyses are exploratory. The study uses one data vendor, whose quote timing is undocumented, and an index hedge without transaction or financing costs. The intervals hold the fitted hedges fixed, so they omit the fits' estimation error, and a withdrawn, unreviewed simulation suggested under-coverage in the simulated settings. Yearly comparisons are pointwise, with no multiplicity adjustment. The executive summary ends with a validation conclusion: conditions of use and what to monitor.

## Reproducing

[`REPRODUCING.md`](REPRODUCING.md) gives every step. The full test suite and the rebuild need the boot camp's lecture repository at commit b2709e9, with `ERDOS_LECTURE12` set to its `Fall 2026/Lecture 12` folder.

- **Without the vendor data.** These commands install the locked environment, run the tests, and re-execute every notebook, 00–11, from the committed tables in `results/`:
  ```
  uv sync --locked
  uv run pytest
  uv run python -I scripts/make_notebooks.py
  ```
  The notebooks are generated from the cell definitions in [`scripts/make_notebooks.py`](scripts/make_notebooks.py), so their narrative and the code that reads `results/` are versioned together. They also open in VS Code or Jupyter on the project's `.venv` kernel.
- **From the raw data.** The rebuild needs the OptionsDX archives and the external files, which are not redistributed here. With them, the pipeline rebuilds every table in `results/`. The 2020 test takes under an hour, and everything about 13 hours. `scripts/check_inputs.py` checks your inputs against the checksums of the files the study used.

`results/runtime_log.csv` records every run, with its commit and wall time. `results/year_ledger.csv` records which years' outcomes were seen, and when. Both keep their rows for the regression tree, the Heston deltas and the coverage simulation, which ran but were withdrawn from the submission (`analysis_plan.md` §15); they are records, not results.

## Repository

| Path | Contents |
|---|---|
| `notebooks/` | The study: 00 the story, then 01–11 (table above), committed with outputs |
| `EXECUTIVE_SUMMARY.md` | The executive summary |
| `analysis_plan.md` | The original plan, its status, its deviation log (§15) and the extension specifications (§16) |
| `DATA.md` | Data sources and every processing rule |
| `REPRODUCING.md` | How to reproduce the results, with and without the vendor data |
| `src/erdos_quant_finance_project/` | The package: parsing, parity, Black–Scholes, pairs, hedging, diagnostics, learners, verdict |
| `scripts/` | Pipeline steps, experiments, figures and the notebook builder, each with usage in its header |
| `tests/` | pytest checks: Greeks against finite differences and the lecture library, parity recovery, known coefficients, training-window boundaries in the core walk-forward, the bootstrap, the verdict table |
| `results/` | Derived tables and figures; per-pair files are regenerable and not committed |

## References

- Hull, J. and White, A. (2017). Optimal delta hedging for options. *Journal of Banking & Finance* 82, 180–190.
- Ruf, J. and Wang, W. (2022). Hedging with linear regressions and neural networks. *Journal of Business & Economic Statistics* 40(4), 1442–1454.
- OptionsDX. End-of-day option chains (data).
- Erdős Institute Quantitative Finance Boot Camp, Fall 2026. Lecture 12 option-pricing library.

**Use of AI tools.** This is an individual project. Claude (Anthropic) assisted with code, analysis and drafting. GPT-6 Astra (OpenAI) reviewed key steps and helped in wording the reports. The author directed the work and takes responsibility for its correctness.
