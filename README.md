# The Causal Effect of Arena Occupancy on Referee Foul-Calling in the NBA

**Shalev Hermon (208159400) · Alon Gilad (318280294)** — 097400 Introduction to Causal Inference, Stage 3

---

## The question

Does a **capacity crowd** cause NBA referees to favour the home team in foul-calling?

- **Treatment (T):** binary high/low arena occupancy. Primary definition: *sell-out* (occupancy ≥ 1.00, chosen on mechanism grounds); *median split* (≥ 0.982) carried as a robustness contrast.
- **Outcome (Y):** foul differential = `away_pf − home_pf` (positive ⇒ home-favouring officiating).
- **Design:** conditional ignorability given a six-group confounder block read off the causal graph (star presence, team quality, game importance, season/era, scheduling/rest, recent form). The COVID empty-arena seasons are excluded, so identification rests entirely on variation *among normally-attended games* — which makes **positivity (overlap)** the binding constraint of the whole design.

**Headline result:** the naive home-favouring association (+0.24 fouls) is confounding, not effect. After adjustment, the effect of a sell-out crowd is **statistically equivalent to zero within ±0.5 fouls** and its magnitude never exceeds half a foul across 46 specifications.

---

## Pipeline

| # | Notebook | Role | Key outputs |
|---|----------|------|-------------|
| 1 | `stage_eda_dataprep.ipynb` | Cleaning, outcome/treatment construction, EDA, naive contrasts, pre-adjustment balance | `outputs/nba_analytic_table.csv`, `outputs/feature_manifest.json` |
| 2 | `stage3_estimation_partA_*.ipynb` | **Outcome-blind** propensity & overlap diagnostics; fixes estimands and trimming rule | `outputs/positivity_report.json` |
| 3 | `stage3_estimation_partB_*.ipynb` | Effect estimation (4 estimators + AIPW), balance check, bootstrap CIs, TOST | `outputs/estimates_partB.csv/.json` |
| 4 | `stage3_estimation_partC_*.ipynb` | Sensitivity battery over seven axes + unmeasured-confounding simulation & E-value | `outputs/sensitivity_summary.json` |

Run order: 1 → 2 → 3 → 4 (each consumes the previous one's `outputs/`). Dependencies: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `sortedcontainers`. Global seed 268 throughout.

---

## Notebook 1 — Data preparation, EDA, naive estimates

**Data:** 4,915 games, seasons 2021-22 through 2024-25 (COVID seasons excluded), one row per game, no duplicate IDs.

**Cleaning (all rules parameterized and inherited downstream):**
- 1 gross outlier removed (San Antonio at the Alamodome, Jan 2023: attendance ≈ 68k against a misrecorded ~18.7k capacity ⇒ occupancy 3.65).
- 15 rows dropped for missing occupancy; 63 season-opening rows dropped (no prior form/rest features).
- Standing-room rows (1.00 < occupancy ≤ 1.20, ~24% of games) retained as genuine.
- **Final analytic table: 4,836 games.**

**Treatment source:** occupancy is heavily concentrated at the ceiling — median game 98.2% full, upper quartile sold out. This concentration *is* the positivity concern.

![Occupancy distribution](outputs/figures/nb1_occupancy_dist.png)

| Cut | Threshold | Treated | Control | Treated share |
|-----|-----------|---------|---------|---------------|
| median | 0.982 | 2,442 | 2,394 | 0.505 |
| sell-out | 1.000 | 1,809 | 3,027 | 0.374 |

**Adjustment set:** 23 numeric/binary confounders + `season` (categorical), all strictly pre-tip-off. 24 post-treatment columns (points, shooting, the foul counts themselves) explicitly barred from adjustment.

**Naive (confounded) contrasts:** median +0.424 fouls; sell-out +0.240 fouls.

**Pre-adjustment imbalance:** 13/23 confounders exceed |SMD| > 0.1 under the median cut, 10/23 under the sell-out cut; worst is `home_winpct_before` (SMD 0.718). Strong, star-laden home teams both fill arenas and play distinctively — the confounding story the DAG predicts.

![Pre-adjustment covariate balance (Love plot)](outputs/figures/nb1_love_pre.png)

---

## Part A — Propensity, overlap, and the positivity verdict (outcome-blind)

The outcome column is **dropped immediately after loading** — every decision here is made without seeing Y. Propensities are five-fold cross-fitted (logistic primary, random forest triangulation).

**Overlap ledger (cross-fitted):**

| cut / model | AUC | ESS-ATE % | ESS-ctrl-ATT % | % outside support | % outside [0.10, 0.90] | max ATE weight |
|---|---|---|---|---|---|---|
| median / logistic | 0.708 | 82.7 | 52.5 | 1.12 | 0.77 | 9.7 |
| median / rf | 0.718 | 88.4 | 67.0 | 0.14 | 0.00 | 7.3 |
| sell-out / logistic | 0.726 | 72.0 | 46.6 | 0.79 | 4.24 | 15.5 |
| sell-out / rf | 0.739 | 73.7 | 61.4 | 0.97 | 4.71 | 15.7 |

![Cross-fitted propensity overlap by treatment arm](outputs/figures/partA_overlap.png)

**Verdict (persisted to `positivity_report.json`):**
- Positivity is **not violated** — essentially no games outside common support; moderate AUCs mean confounded but not deterministic assignment.
- The sell-out cut is retained as **primary on theory** (mechanism saturation at capacity); overlap governs only what it can estimate.
- **Primary estimand: ATT** at the sell-out cut. ATE is secondary, reported only under a pre-registered **[0.10, 0.90] common-support trim**. Median split carries the ATE as robustness.
- Matching rule fixed in advance: 1:1 nearest-neighbour on logit propensity, caliper = 0.2·SD(logit).

---

## Part B — Effect estimation

All design choices inherited from Part A. Four estimators per the course tutorials; CIs from a stratified nonparametric bootstrap (400 replicates, propensity refit per replicate).

**Primary result — sell-out ATT** (naive: +0.240; matched pairs 1,565 of 1,809 treated):

| Estimator | ATT | 95% CI |
|---|---|---|
| S-learner | −0.137 | [−0.393, +0.149] |
| T-learner | −0.215 | [−0.493, +0.079] |
| IPW (Hájek) | −0.195 | [−0.502, +0.133] |
| Matching | −0.094 | [−0.456, +0.198] |

Every adjusted estimator collapses the naive positive contrast toward (slightly past) zero.

![Sell-out ATT forest plot](outputs/figures/partB_att_forest.png)

**Post-adjustment balance (§5b):** max |SMD| falls from 0.718 pre-adjustment to **0.086** after ATT weighting and **0.043** in the matched sample; imbalanced confounders (|SMD| > 0.1): 10 → **0** → **0**. The re-balancing estimators demonstrably compare like with like.

![Covariate balance before vs after re-balancing](outputs/figures/partB_balance_love.png)

**Secondary — sell-out ATE on the pre-registered trim** (4,631 of 4,836 games kept):

| Estimator | ATE | 95% CI |
|---|---|---|
| S-learner | −0.117 | [−0.389, +0.177] |
| T-learner | −0.056 | [−0.348, +0.229] |
| IPW (Hájek) | −0.099 | [−0.406, +0.190] |

The IPW normalization contrast confirms the convention correction: Hájek −0.099 and Horvitz–Thompson −0.107 agree, while the (biased) tutorial-slide formula returns −0.009 (its bias was verified by simulation: it returns ≈4 when the truth is 2).

**Robustness — median-split ATE** (naive: +0.424): S-learner +0.148, T-learner +0.158, IPW +0.125 — roughly a third of the naive association survives adjustment, all CIs spanning zero.

**Outcome-model diagnostic:** CV-RMSE ≈ SD(Y) (R² ≈ +0.011) — the covariates barely predict the foul differential. The estimates are close to covariate-adjusted mean contrasts, not artifacts of a rich outcome model.

**Beyond the toolkit (§8b):**
- **AIPW (doubly robust)** — consistent if *either* the outcome or propensity model is right: sell-out ATT **−0.178** [−0.483, +0.139]; trimmed sell-out ATE −0.098 [−0.423, +0.192]; median ATE +0.126 [−0.167, +0.415]. All inside the cluster of the four course estimators.
- **TOST equivalence** at margin ±0.5 fouls: all four ATT estimators' 90% bootstrap CIs lie inside the margin ⇒ **statistically equivalent to zero at the 5% level**.

![All estimands, 95% bootstrap CIs](outputs/figures/partB_all_forest.png)

---

## Part C — Sensitivity analysis (seven axes)

**Axis 1 — Trimming (ATE):** sell-out Hájek ATE moves only from −0.145 (untrimmed) to −0.099 (trim [0.10, 0.90]); median ATE from +0.125 to +0.111. The trim boundary does not drive the result.

**Axis 2 — Matching specification (ATT):** across caliper widths {0.1, 0.2, 0.3}·SD, replacement on/off, and full-covariate Mahalanobis distance, the ATT spans [−0.113, +0.114]. Without-replacement specs are uniformly small-negative; with-replacement drifts mildly positive; Mahalanobis lands at **−0.001**.

**Axis 3 — Treatment threshold (ATT):** the least comfortable axis. At cut ≥ 1.00 the ATT is negative (−0.14 to −0.22); at ≥ 0.98 it turns mildly positive (+0.11 to +0.24); the pre-registered extreme-groups tercile design (emptiest vs fullest third, n = 3,421) returns essentially zero (−0.13 to +0.00). The sign at the exact boundary is not a stable feature of the data; the magnitude is. (A continuous dose-response analysis would resolve the shape but lies outside the course's binary-treatment toolkit; the extreme-tercile design is its binary analogue.)

**Axis 4 — Propensity model:** logistic / random forest / gradient boosting give IPW-ATT −0.195 / −0.113 / −0.136 and matching-ATT −0.146 / −0.100 / −0.213. No model choice changes the story.

**Axis 5 — Leave-one-season-out:** dropping 2021-22 (the first post-COVID season) pulls the ATT to ≈ 0 or mildly positive; dropping either later season pushes it more negative (to ≈ −0.38). Real cross-season heterogeneity, but every deletion keeps the magnitude small.

**Axis 6 — Franchise fixed effects (home-team identity):** primarily a **positivity finding**. Team identity nearly determines the treatment: 14 of 30 teams essentially always/never sell out, propensity AUC jumps 0.726 → **0.950**, and 57% of games fall outside [0.10, 0.90]. The four FE estimates scatter (−0.47 to +0.16) and are diagnostics, not preferred estimates — yet even the most strained stays under the half-foul bar. (Data note: some "never sell out" franchises, e.g. the Lakers, reflect listed-capacity denominators rather than empty seats.)

**Axis 7 — Unmeasured confounding:**
- **Simulation:** a hidden confounder must satisfy Δ·β ≈ **0.66** (arm imbalance in SD × fouls per SD) to manufacture a practically meaningful +0.5-foul effect — e.g. a 0.5 SD imbalance would need β ≈ 1.32 fouls/SD, ~**4.2×** the most outcome-predictive covariate we measured (0.32 fouls/SD).
- **E-value:** explaining away the observed near-null needs only 1.21 (trivial — the estimate is already ~0); *manufacturing* a +0.5-foul effect needs **1.51** — risk-ratio associations of ~1.5 with both treatment and outcome beyond the 24 adjusted covariates.

![Corrected ATT under an unmeasured confounder](outputs/figures/partC_simulation.png)

**Synthesis over 46 distinct specifications** (baseline counted once):

| Statistic | Value |
|---|---|
| ATT range | [−0.471, +0.241] |
| ATT median | −0.084 |
| Share negative | 65.2% |

![Distribution of the ATT across 46 distinct specifications](outputs/figures/partC_spec_histogram.png)

---

## Conclusion

- **Robust: the magnitude.** No specification among 46 reaches the ±0.5-foul practical bar. TOST makes this a positive claim: the sell-out ATT is statistically equivalent to zero within half a foul.
- **Not robust: the sign.** Mildly negative on balance, but it crosses zero under identifiable perturbations (cut at 0.98, matching with replacement, dropping 2021-22, two FE estimators). Honest reading: *indistinguishable from zero*, not *reliably below zero*.
- **Open: unmeasured confounding** — a confounder ~4× stronger than anything measured would be needed to overturn the null; implausible but not impossible, and stated as a live limitation.
- **Literature positioning:** the COVID "ghost games" studies (Endrich & Gesche 2020; Fischer & Haucap 2021; Scoppa 2021) find crowds matter at the *extensive* margin (crowd vs none). We find no effect at the *intensive* margin (packed vs nearly-full) — consistent with crowd influence **saturating well below capacity**, since even our "low-occupancy" arm averages a ~90%-full arena.

**Bottom line:** under conditional ignorability within the post-COVID normal-attendance regime, the data provide no evidence that a capacity crowd shifts NBA foul-calling toward the home team — a defensible, honestly-bounded null.

---

## Reproducing

```bash
# data file ships as .csv.xls; Notebook 1 expects the .csv name:
cp "data/nba_games_2020_2025_no_covid_enhanced.csv.xls" "data/nba_games_2020_2025_no_covid_enhanced.csv"

pip install pandas numpy scikit-learn matplotlib sortedcontainers nbconvert

jupyter nbconvert --to notebook --execute --inplace stage_eda_dataprep.ipynb
jupyter nbconvert --to notebook --execute --inplace stage3_estimation_partA_208159400_318280294.ipynb
jupyter nbconvert --to notebook --execute --inplace stage3_estimation_partB_208159400_318280294.ipynb   # ~15 min (bootstrap)
jupyter nbconvert --to notebook --execute --inplace stage3_estimation_partC_208159400_318280294.ipynb   # ~5 min
```

All stochastic steps are governed by `RANDOM_SEED = 268`; the full pipeline reproduces the numbers above exactly.
