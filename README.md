# Predicting Which Developers Benefit from AI Coding Assistants

**Berkeley Professional Certificate in Machine Learning and Artificial Intelligence**
**Capstone Project — Govinda Fichtner**

> Full analysis: [`capstone_eda_final.ipynb`](capstone_eda_final.ipynb)

---

## Executive Summary

Organizations are spending billions on AI coding tools under the assumption that they boost developer productivity. The data tells a more complicated story.

This project analyzed two datasets:

- **49,123 developers worldwide** (Stack Overflow 2025 survey) sharing how AI tools affect their work — filtered to **27,852 active developers** with non-null AI-impact responses.
- **246 controlled tasks** across 16 experienced developers (METR 2025 randomized experiment) measuring actual versus predicted task completion times.

**The core finding**: developers systematically overestimate AI's productivity benefits by roughly 50 percentage points on the kind of tasks in the METR study. Experienced developers using AI took **31.5% longer** on average (raw means) while predicting they'd be **22.8% faster**. Yet in surveys, only **1 in 6 developers (16.3%)** reports that AI has changed how they work *to a great extent*.

> *Note on the slowdown figure*: METR's published paper reports a ~19% adjusted slowdown after statistical controls for task heterogeneity. The 31.5% above is the raw-mean slowdown on the unfiltered task set in this CSV. Both figures support the same qualitative finding — AI made experienced developers slower on these tasks while they predicted they'd be faster.

Using machine learning, this project builds a model that predicts — from observable developer characteristics — who is likely to report genuine productivity gains from AI tools. This enables organizations to target AI tool investments, design better onboarding, and set realistic expectations for ROI.

---

## Key Findings

| Finding | Evidence |
|---|---|
| AI tools slow experienced developers down on these tasks | METR RCT raw means: AI 119.5 min vs no-AI 90.9 min → +31.5% slower (Mann-Whitney p = 0.038) |
| Developers think AI helps while it hurts | +22.8% predicted speedup vs. -31.5% actual outcome → 54-pp perception gap |
| Only 1 in 6 reports genuine impact | 16.3% positive class rate among 27,852 active developers |
| Favorable AI sentiment is the strongest predictor | LR coefficient ≈ +1.30 on `AISent_encoded` (note: attitudinal proxy — see caveats) |
| Daily AI usage is a strong positive predictor | LR coefficient ≈ +0.82 on `is_ai_daily_user` |
| Trust in AI accuracy is a meaningful positive predictor | LR coefficient ≈ +0.36 on `AIAcc_encoded` |
| Seniority slightly reduces predicted benefit | LR coefficient ≈ -0.17 on `YearsCode` |

---

## Business Recommendations

1. **Roll out AI tools to junior/mid-level developers first.** They show both higher daily-usage rates and better self-reported outcomes. Senior developers need structured onboarding focused on *when* AI helps versus *when* it hurts.

2. **Measure before declaring victory.** ROI claims based on developer self-report are inflated by ~50 percentage points relative to the METR experiment. Use DORA metrics (deployment frequency, lead time, change failure rate, time-to-restore) to track *objective* outcomes before and after AI tool rollout.

3. **Invest in trust-building training, not just tool training.** Trust in AI output accuracy is among the top predictors of reported productivity gains. Training on *when to trust versus verify* AI output is likely to improve outcomes more than training on tooling mechanics.

4. **Protect senior engineers on complex codebases.** The METR experiment's clearest signal: experienced developers on familiar code are most likely to be slowed by AI. In B2B SaaS environments with large legacy codebases, this risk is especially salient.

---

## Data Sources

| Dataset | File on disk | Size | Source | Role |
|---|---|---|---|---|
| Stack Overflow Developer Survey 2025 | `data/Stack-Overflow-2025.zip` (loaded as `survey_results_public.csv`) | 49,123 respondents × 170 columns | stackoverflow.com/research | Primary ML dataset (target + features) |
| METR RCT: AI Impact on Developer Productivity | `data/metr_data_complete.csv` | 246 tasks across 16 developers | github.com/METR/Measuring-Early-2025-AI-on-Exp-OSS-Devs | Ground truth on the perception-reality gap |

The Stack Overflow zip also contains a schema CSV and a survey-tool PDF; only `survey_results_public.csv` is loaded by the notebook. The zip is kept unchanged from the Stack Overflow distribution.

---

## Model Performance

Three classification models were trained to predict which developers report genuine AI productivity impact. All models used stratified 5-fold cross-validation; Random Forest and Gradient Boosting were additionally tuned via GridSearchCV. Logistic Regression serves as the interpretable baseline at default regularization (`C=1.0`).

| Model | F1-Score (Test) | ROC-AUC (Test) | Best CV F1 |
|---|---|---|---|
| Logistic Regression (baseline) | 0.508 | 0.858 | 0.520 |
| **Random Forest (tuned, winner)** | **0.532** | **0.855** | **0.549** |
| Gradient Boosting (tuned) | 0.418 | 0.859 | 0.463 |

**Why F1-Score?** Only 16.3% of developers report genuine AI productivity gains (the positive class). Accuracy alone would be misleading — a model predicting "no impact" for everyone would score 84% accuracy while being useless. F1-Score balances finding the true positive cases against false alarms.

**Why Random Forest wins on F1.** It captures non-linear interactions between experience level, trust, and tool usage that Logistic Regression cannot represent. Gradient Boosting underperforms on F1 because, unlike LR and RF, `GradientBoostingClassifier` does not support `class_weight='balanced'`, so the minority class is under-represented in its training signal.

**Interpretation.** ROC-AUC ≈ 0.86 across all three models indicates the *ranking* signal is robust across model families. The model should be used for population-level strategy (e.g., who to prioritize for AI tool licenses), not individual hiring or licensing decisions.

---

## Statistical Tests

- **Mann-Whitney U** (one-sided, AI > no-AI on task completion time): p = 0.038. Effect-size magnitude (|rank-biserial r| ≈ 0.13) is small but the direction is clear.
- **One-sample t-test** (developer predicted speedup > 0): p ≈ 3 × 10⁻⁵⁹. Developers systematically expect AI to help — and they're systematically wrong on this task set.

The notebook (Section 6.5) includes plain-English interpretation of both tests.

---

## Technical Details

### Methods

- Binary classification target: `AIAgentChange == "Yes, to a great extent"` (16.3% positive class).
- 10 engineered features: work experience, coding years, AI usage frequency, debugging frustration, confidence loss, AI trust score, AI sentiment, Cursor IDE usage, company size, seniority flag.
- Pipeline: `StandardScaler` → classifier (`class_weight='balanced'` where supported).
- Tuning: GridSearchCV with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `scoring='f1'`.
- 24 RF parameter combinations × 5 folds = 120 fits; 16 GB combinations × 5 folds = 80 fits.

### Key Caveats

- The target variable is self-reported perception (`AIAgentChange = "Yes, to a great extent"`), not measured throughput. Developers who feel positive about AI may be more likely to *report* genuine impact even if the impact isn't there.
- `AISent_encoded` is an attitudinal proxy that may overlap conceptually with the target. LR coefficients are *predictive associations*, not causal drivers.
- The METR experiment had only 16 developers and 246 tasks — findings should be replicated at scale before being treated as a general productivity claim.
- The model has a meaningful false-positive rate. It should not drive individual hiring, firing, or licensing decisions; population-level strategy only.
- Survey data reflects developer attitudes in mid-2025; the AI tool landscape is evolving rapidly, and any specific number here may change within months.
- `GradientBoostingClassifier` cannot directly take `class_weight`; this asymmetry is why GB underperforms LR/RF on F1 despite similar ROC-AUC.

### Repository Structure

```
capstone-eda/
├── README.md                          # This file
├── capstone_eda_final.ipynb           # Final analysis notebook (Module 24)
├── capstone_eda_baseline.ipynb        # Module 20.1 baseline (kept for diff comparison)
├── Capstone_Problem_Statement.md      # Original assignment description
├── .gitignore
└── data/
    ├── Stack-Overflow-2025.zip        # SO 2025 survey
    └── metr_data_complete.csv         # METR RCT data
```

### Environment

Python 3.13, pandas, numpy, scikit-learn ≥ 1.3, matplotlib, seaborn, scipy ≥ 1.6 (for `alternative=` in `mannwhitneyu` / `ttest_1samp`).

---

## Next Steps

1. **Expand modeling.** Add K-Means developer-persona clustering to segment the 27,852 survey respondents into archetypes (AI power user, AI skeptic, AI-slowed senior, AI-curious junior) and test whether different interventions work for different personas.

2. **Cross-validate with another survey.** Add JetBrains 2025 survey data (24,534 developers, 500+ questions) to cross-validate these findings against an independent dataset and developer population.

3. **Design a measurement study.** Use DORA metrics + AI tool usage logs to construct *objective* productivity labels for a subset of developers, then retrain the model with non-self-reported outcomes. This addresses the central limitation of perception-based labels (the strongest single predictor is currently an attitudinal proxy).

4. **Build a decision-support tool.** A simple scoring model that takes 5 observable developer characteristics as input and returns a probability of genuine AI productivity benefit — actionable for technology leaders making licensing and training decisions, with explicit confidence bounds.

---

## References

- METR (2025). *Measuring the Impact of Early-2025 AI on Experienced Open-Source Developer Productivity*. github.com/METR/Measuring-Early-2025-AI-on-Exp-OSS-Devs
- Stack Overflow (2025). *2025 Developer Survey*. stackoverflow.com/research/developer-survey
- DORA (2025). *Accelerate State of DevOps Report*. dora.dev
- GitClear (2025). *AI Copilot Code Quality Research 2025*
