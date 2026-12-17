# Does Hull and White’s minimum-variance delta hedge SPX options better? A model validation, 2011–2023

## Bottom line

Does adjusting the Black–Scholes delta for changing volatility improve daily SPX option hedges? A dealer can hedge market exposure with an instrument such as index futures; here the index change itself serves as a frictionless proxy. The Black–Scholes delta treats volatility as fixed, although implied volatility—the volatility consistent with an option’s price—tends to rise when the index falls. Hull and White’s minimum-variance delta corrects for this response, using monthly regressions on past prices. Its normalized Gain is the fraction of the Black–Scholes delta’s squared one-day hedging error that it removes, after dividing each error by the starting index level.

**The pre-specified SPX 2020 test is inconclusive.** The minimum-variance delta removed 18.5% of the normalized squared error for calls and 12.0% for puts (22.2% and 19.0% in squared dollars per contract). The mean monthly Gains were only 0.006 and 0.003. The March 2020 crash concentrated the error in a few sessions, and the 95% intervals, about −0.36 to +0.46 for calls and −0.45 to +0.46 for puts, allow substantial gains and losses, so neither an improvement nor a loss is established; the plan included no advance power calculation. The verdict rule was committed before any 2020 hedging outcome was computed. All 11 pre-specified robustness variants preserve the verdict, though wide intervals limit what that agreement establishes.

Repeated out of sample with monthly fits on the preceding 12 months, the correction usually helps: its median yearly normalized Gain is 15.1% for calls and 12.0% for puts over 2011–2023, and 12.4% and 10.0% over 2015–2023, the span common to all fitting windows. Gains are near zero or negative in 2022–2023, coinciding with a weaker response of implied volatility to index moves.

An exploratory constant correction achieved similar annual Gains to the three-coefficient model; the study did not establish equivalence. Against the two pre-specified scaling rules, pointwise intervals favour the minimum-variance delta in many years (§4.3). The fixed scaling has similar medians over 2015–2023 but larger losses in 2022–2023. The tested machine-learning corrections add little, and two using market features fail badly during the crash.

![Yearly normalized Gain of the minimum-variance delta over the Black–Scholes delta, SPX, 2011–2023](results/figures/summary_yearly_gain.png)

*Figure 1. Yearly normalized Gain of the minimum-variance delta over the Black–Scholes delta, SPX, 2011–2023, calls and puts, with 12-, 36- and 60-month fits and 95% session-block bootstrap intervals. Grey marks years whose hedging outcomes the project had not previously used (2011–2013 and 2021–2023). Orange marks the pre-specified 2020 test.*

## 1. The problem

We replace the standard Black–Scholes delta with alternative hedge ratios, mainly Hull and White’s minimum-variance delta, the right-hand side of their equation (2):

$$
\delta_{\mathrm{MV}}\approx\delta_{\mathrm{BS}}
+\nu_{\mathrm{BS}}\frac{\partial E[\sigma_{\mathrm{imp}}]}{\partial S}.
$$

Here $S$ is the index level and $\sigma_{\mathrm{imp}}$ is implied volatility. Vega, $\nu_{\mathrm{BS}}$, measures the option price’s sensitivity to volatility. The correction hedges the expected volatility response to an index move.

The main rules, simplest first, are four:
1. the Black–Scholes delta, the benchmark;
2. the fixed 0.9/1.1 scaling: 0.9 times delta for calls, 1.1 times delta for puts;
3. the fitted scaling, $a\delta$, with $a$ fitted monthly;
4. the minimum-variance delta, with three coefficients fitted monthly.

The exploratory challengers are a constant correction; polynomials in delta of degrees 0–8, and a separate rule whose degree is selected by validation; a relaxed Hull–White rule with a free delta multiplier; Ruf and Wang’s delta–vega–vanna regression; and LightGBM corrections using delta alone or market features.

The question matters to dealers who hedge daily, and to the teams that validate their models. Black–Scholes leaves the volatility response unhedged. Hull and White read the evidence as favouring volatility feedback (higher volatility raises required returns and lowers prices) over leverage as its cause.

## 2. Data

OptionsDX supplies end-of-day SPX and SPY quotes for 2010–2023, and AAPL, NVDA, TSLA, QQQ and SLV quotes for 2016–2023. Underlying levels come from FRED for the S&P 500 (Cboe before 2016-10), from Nasdaq for SPY (Stooq before 2016-11), and from vendor snapshots for the five stocks and ETFs. Dividends come from SSGA for SPY and from Nasdaq for AAPL, NVDA and QQQ.

Each observation pairs one contract at consecutive closes: 1.06 million pairs in SPX 2020, and about 7.6 million over 2011–2023. The sample requires at least 14 days to expiry, an absolute delta of 0.05–0.95, and trading on day one. Data handling is documented in the README and `DATA.md`.

## 3. Methodology

Hull and White’s equation (5) specifies the fitted rule:

$$
\delta_{\mathrm{MV}}=\delta_{\mathrm{BS}}
+\frac{\nu_{\mathrm{BS}}}{S\sqrt{T}}
\left(a+b\delta_{\mathrm{BS}}+c\delta_{\mathrm{BS}}^2\right).
$$

Here $T$ is the time to expiry in years. The $1/S$ factor makes volatility respond to index returns rather than to point moves. The $1/\sqrt{T}$ factor is Hull and White’s empirical maturity scaling. The quadratic lets the correction vary across strikes. Least squares fits the coefficients separately for calls and puts.

For a hedge ratio $h$, the error is $e=(\Delta f-h\Delta S)/S$, where $\Delta f$ is the option’s mid-price change and $S$ is the day-one index level. All Gains use this normalization unless explicitly labelled as dollar comparisons. The Gain is $1-\mathrm{SSE}(\mathrm{rule})/\mathrm{SSE}(\mathrm{Black\text{–}Scholes})$, using sums of squared errors on identical pairs. A Gain of 0.10 means 10% less squared error, or about 5% lower root-mean-square (RMS) error. The pooled Gain weights monthly Gains by each month’s Black–Scholes squared error; the mean monthly Gain gives each month equal weight.

Monthly fits use trailing 12-month windows, with 36- and 60-month alternatives. Each fit hedges only the following month, and training pairs must end before the test month starts. Before 2020 was opened, a rehearsal on 2018–2019 and a dry run of the test script on 2019 checked the code and the model’s form.

The walk-forward repeats this chronological protocol over 2011–2023. The project had not previously used hedging outcomes for 2011–2013 or 2021–2023, grouped by hedge-start date. The earlier years overlap the published studies’ samples; only 2021–2023 are later than both. Bootstrap intervals resample trading days rather than options, because options share each day’s index move. Yearly and episode intervals are pointwise, without adjustment for multiple comparisons.

The exploratory analyses are all descriptive. They cover the additional rules, an SPY replication, parameter stability, the polynomial degree and the maturity scaling, the correction’s level and shape, the published benchmarks, books, 5- and 10-day held positions, reduced training data, short-dated options, and five stocks and ETFs. The original plan already included the walk-forward, a degree 0–3 polynomial check in the rehearsal and a boosted challenger. The fuller polynomial and LightGBM comparisons (§§16.7–16.8) were committed on 5 November before their own runs, after earlier 2020 results were available, and the plan’s log records those results as seen. Stress episodes are defined from the S&P 500 close alone: 20-day realized volatility above 25%, or a peak-to-trough drawdown of at least 10%. Episode Gains use the walk-forward’s fits, and stress and calm sessions are compared by year.

## 4. Principal findings

### 4.1 The confirmatory test

The verdict for 2020 under the pre-specified rule is Inconclusive: neither option type’s 95% lower bound is above zero (table below). The minimum-variance delta is not distinguished from either scaling rule.

For perspective, the Black–Scholes delta alone removes 92–95% of the unhedged normalized squared error. The stress period, 24 February to 30 April, contains 80–86% of the year’s normalized Black–Scholes squared hedging error, and ten sessions contain 65–73%. The lower confidence bounds lie 0.54 and 0.57 below the call and put estimates. These gaps describe the precision achieved in 2020; the plan specified no advance power calculation.

| Hedge rule | Coefficients fitted | SPX 2020, calls | SPX 2020, puts | Median yearly Gain 2015–2023, calls / puts (12-month fits) |
|---|---|---|---|---|
| Fixed 0.9/1.1 scaling (Ruf and Wang's rule of thumb) | 0 | 0.181 [−0.13, 0.34] | 0.021 [−0.30, 0.23] | 0.125 / 0.099 |
| Fitted scaling $a\cdot\delta$ | 1 | 0.151 [−0.32, 0.36] | −0.076 [−0.52, 0.22] | 0.120 / 0.060 |
| Constant correction | 1 | 0.190 [−0.32, 0.46] | 0.120 [−0.44, 0.46] | 0.119 / 0.105 |
| Minimum-variance delta (Hull and White) | 3 | 0.185 [−0.36, 0.46] | 0.120 [−0.45, 0.46] | 0.124 / 0.100 |

All entries are normalized Gains over the Black–Scholes delta. Brackets are 95% session-block bootstrap intervals. The constant correction’s 2020 values come from the walk-forward, which uses the same 12-month fits as the 2020 test. The constant was evaluated in the later exploratory walk-forward.

### 4.2 Years and stress episodes

Yearly Gains are mostly 0.10–0.25 through 2021, and about zero in 2022–2023. With 12-month fits, estimated Gains were positive for both types in every year through 2021. Seven of the 26 pointwise 95% intervals lie wholly above zero and none wholly below; the four smallest positive lower bounds range from about 0.019 to 0.035, and §6 discusses the intervals’ coverage. Among the six years previously unused by the project, three of twelve intervals lie wholly above zero.

Pointwise intervals favour the correction for calls in the 2011 drawdown and for both types in the 2015–2016 and February 2018 drawdowns. In the September–December 2022 volatility episode both intervals lie below zero, with Gains of −0.52 for calls and −0.56 for puts. SPY gives a cross-instrument check on the same market shocks. Its 2020 verdict is inconclusive and post hoc, since the initial exploratory SPY results were seen before the full replication was specified. Its put Gains lie between 17% and 28% in nine of the eleven years through 2021.

### 4.3 Complex against simple rules

With 12-month fits, 14 of 26 pointwise intervals favour the minimum-variance delta over the fixed scaling and two favour the fixed scaling, both in 2018. Against the fitted scaling, twelve favour the minimum-variance delta and none favour the fitted scaling.

For SPX with 12-month fits, the constant correction, every polynomial degree and the delta-only LightGBM correction all stay within about 0.015 a year of the minimum-variance delta. Ruf and Wang’s delta–vega–vanna regression is slightly worse: median Gains of −0.011 / −0.004 relative to it, and −0.175 for 2020 puts.

The LightGBM corrections that use market features fail in the crash. With hyperparameters tuned on 2019, their squared error for 2020 puts was 9.0 and 10.7 times Black–Scholes’; with the walk-forward’s tuning schedule, 2.6 and 2.7 times. The March crash took their features outside the training range. These comparisons concern the tuning schedules tested here.

### 4.4 The level and assumption checks

The level replaces the quadratic with one constant: the hedge’s assumed sensitivity of implied volatility to the index. A level of −0.13 means a 1% index fall raises implied volatility by 0.13 volatility points at one year to expiry, or 0.26 at three months. The fitted quadratic, averaged over the training options with the regression’s weights, equals this constant exactly.

The level supplies the Gain; variation across strikes adds only −0.014 to +0.015 a year. The individual coefficients are poorly identified, but the level is well identified.

The level varies over time. Fits 12 months apart differ by more than two reported standard errors in 19% of call and 10% of put comparisons. These standard errors omit serial dependence across sessions, so the counts may overstate the instability; the effect is not quantified.

With 12-month fits, degrees 0–8 give essentially the same Gain. Maturity powers $T^{-\alpha}$ for $\alpha=0,0.25,0.75,1$ never consistently beat $1/\sqrt{T}$.

### 4.5 Extensions and published benchmarks

**Books.** We score each day’s average error across all calls, all puts, or long-volatility positions in out-of-the-money options, giving each contract equal weight; a risk reversal (long out-of-the-money calls, short out-of-the-money puts) is the control. For SPX calls, the median yearly normalized Gain over 2011–2023 is 0.22 on the book against 0.15 per option; on the risk reversal it is 0.04 against 0.16. Losses can grow too. On a given book, the difference between hedge rules depends on their signed average hedge ratios. The fixed scaling and minimum-variance delta have similar median performance on these books.

**Held positions.** These tests accumulate the error over 5 or 10 days, rehedging daily. In 2011–2019 the Gain rises from 12–13% one day at a time to 19–20% over 5 days on the same pairs; on the 10-day paths it rises from 12–15% to 24–34%. Over individual years the path Gain exceeds its matched one-session Gain in eight of thirteen years for each type at five days, and seven for calls and eight for puts at ten days. No interval was computed for these differences. Losses can grow over longer paths too.

**Data starvation.** These tests keep fewer options per training day, or shorten the training window. With three options per type per training session, the median yearly Gain relative to the full-data fit was −0.010 for calls and −0.007 for puts over 2011–2023. One- and two-month windows lose 0.03–0.07. A three-month window improved the 2022 put Gain from −0.058 to +0.047, but trailed the 12-month fit in nine of thirteen call years and eight of thirteen put years.

Among the stocks and ETFs, AAPL gains a little; NVDA, TSLA and SLV gain little or lose; QQQ keeps positive point estimates in 2022 and loses on both types in 2023. The stock analysis does not isolate earnings announcements. For SPX options under 14 days, the median yearly Gains over 2015–2023 are 0.061 for calls and 0.005 for puts. For options under three days, the medians are near zero over 2011–2023.

**Published benchmark.** With 36-month fits over 2013–2015, our mean monthly Gains are 0.10 for calls and 0.09 for puts, against Hull and White’s 0.26 and 0.23 over January 2007–August 2015; our pooled Gains are 0.22 and 0.25. The samples and periods differ, and the gap in mean monthly Gains remains unexplained.

## 5. Financial interpretation

The correction hedges the expected volatility response. In the three all-long SPX books, the median share of daily Black–Scholes mean squared error that survives averaging is about 70%; the risk reversal retains much less, so the book’s composition matters. The size of the response matters more than its shape across strikes. For near-the-money options 20–60 days from expiry, the measured response fell from 0.55 volatility points per 1% index fall in 2021 to 0.13 in 2022–2023, and the Gain fell with it.

**Drift.** For one-day hedges, we follow Hull and White’s specification, with no intercept and no theta adjustment. Subtracting one day’s theta changes the 2020 Gains by at most 0.011.

For the long-option position that $e$ represents, the correction leaves the position slightly longer the index, because it under-hedges calls and over-hedges puts. Its five-day mean error exceeds Black–Scholes’ by about 0.9 basis points of the index level in 2011–2019. That is consistent with earning some of the index’s upward drift, and the interval for the difference includes zero.

**Where the results are stronger and weaker.**
- **More favourable results** on broad-index options, in the observed drawdowns and in years with a relatively stable volatility response.
- **Weaker results or losses** after the crash entered the training window in April 2020, in rebounds and post-crash periods (late 2018, with intervals including zero, and late 2022, with both intervals below zero), during the weaker volatility response of 2022–2023, on NVDA, TSLA and silver, and near expiry.
- **Mixed results** on books and held positions, where gains and losses can both grow.

## 6. Assumptions, limitations and failure modes

| Assumption | Check | Result |
|---|---|---|
| Volatility response is quadratic in delta | Degrees 0–8, a validated degree, LightGBM on delta | Small economic differences, with some pointwise intervals excluding zero |
| Response scales as $1/\sqrt{T}$ | $T^{-\alpha}$, $\alpha\in\{0,0.25,0.75,1\}$, by year | Not beaten consistently |
| Coefficients remain stable between windows | Coefficient paths; fits 12 months apart | Fails: the level drifts, badly in 2022 |
| No intercept or theta term is needed | Theta-adjusted 2020 variant; held-position mean error | 2020 Gains change by at most 0.011 with theta adjustment; five-day mean-error difference from Black–Scholes about +0.9 bp in 2011–2019, interval includes zero |
| One day is the relevant horizon | 5- and 10-day held positions | Gain grows in 2011–2019 and 2020; losses can grow too |
| Mid quotes are synchronous with the index | Two index-level sensitivities; bid and ask marks | Verdict unchanged |
| Frictionless index hedging | Turnover only | Not tested with costs |

There is one confirmatory year, and it contains a crash. The other analyses are exploratory. The study uses one data vendor, whose quote timing is uncertain, and excludes transaction and financing costs. The bootstrap holds the fitted hedges fixed, omitting their estimation error, and assumes sufficient stability across resampled sessions, which a crash strains. An unreviewed simulation, later withdrawn (§15 of the analysis plan), suggested under-coverage in its simulated settings; the intervals’ actual coverage is unknown. SPY’s held-position test follows a contract only through days on which it traded with at least 14 days to expiry, and the five stocks and ETFs use the vendor’s underlying levels.

The observed failure modes are:
- over-correction after a large market move entered the training window, as in early 2019 and April 2020 on SPX (the stocks’ annual results lack the monthly detail to establish the same mechanism);
- the LightGBM corrections with market features extrapolating outside their training range in March 2020;
- a fixed scaling of delta applied outside the market and period it was read from. Ruf and Wang’s 0.9/1.1 comes from S&P 500 options from 2010 to mid-2019. It fails on SPY calls and single stocks, and on SPX itself in 2022–2023, during a period of weaker measured volatility response.

## 7. Validation conclusion

The evidence supports retaining the minimum-variance delta as a challenger for daily SPX hedging. It is insufficient to recommend adoption. The 2020 test did not establish an improvement, and the later comparisons give little reason to prefer three fitted coefficients over a single fitted level. The main evidence concerns SPX options with at least 14 days to expiry and absolute delta 0.05–0.95, with monthly refits on the preceding 12 months. The results give little support for extending this recommendation to single stocks or options near expiry. A deployment decision would require testing a tradable hedge, with costs, on the intended book.

Monitor the fitted correction, the observed response of implied volatility to index returns, recent hedging error relative to Black–Scholes, and the concentration of losses in individual sessions. Review the hedge when these diverge. The study did not validate a switching rule.

A new test would publish its plan with an independent timestamp before any outcome is examined, assess power and interval coverage in advance, pair the pooled loss with a pre-specified measure less sensitive to extreme sessions, and use fresh data (2024 onward) with synchronized quotes.

## References

- Hull, J. and White, A. (2017). Optimal delta hedging for options. *Journal of Banking & Finance* 82, 180–190.
- Ruf, J. and Wang, W. (2022). Hedging with linear regressions and neural networks. *Journal of Business & Economic Statistics* 40(4), 1442–1454.
- OptionsDX. End-of-day option chains (data).
- Erdős Institute Quantitative Finance Boot Camp, Fall 2026. Lecture 12 option-pricing library.


**Use of AI tools.** This is an individual project. Claude (Anthropic) assisted with code, analysis and drafting. GPT-6 Astra (OpenAI) reviewed key steps and helped in wording the reports. The author directed the work and takes responsibility for its correctness.

*Code, notebooks and reproduction steps: [github.com/biswajit-nag/hull-white-delta-spx](https://github.com/biswajit-nag/hull-white-delta-spx) (see `REPRODUCING.md`).*