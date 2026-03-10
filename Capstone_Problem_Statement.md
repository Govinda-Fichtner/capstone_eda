# Capstone Problem Statement

## Predicting Developer Productivity Outcomes from AI Coding Assistants

**Berkeley Professional Certificate in Machine Learning and Artificial Intelligence**

---

## Problem Overview

**Can we predict which developers will experience actual productivity gains from AI coding assistants based on observable characteristics, and what factors explain the significant gap between perceived and measured productivity improvements?**

Recent research reveals a striking paradox: experienced developers using AI tools complete tasks 19% slower while believing they are 20% faster—a 40-percentage-point perception-reality gap. Meanwhile, industry surveys show 90% adoption and over 80% of developers perceiving productivity increases. This project will use machine learning to identify the developer profiles, organizational contexts, and usage patterns that predict genuine productivity outcomes, enabling organizations to optimize their AI tool investments and adoption strategies.

---

## Data Requirements

| Data Source | Key Variables | Purpose |
|-------------|---------------|---------|
| **Stack Overflow Developer Survey 2024-2025** (~65,000 respondents) https://www.kaggle.com/datasets/edoardogalli/stack-overflow-annual-developer-survey-2025 | AI tools used, perceived productivity, trust ratings, frustration indicators, experience level, languages, job role, company size | Primary dataset for modeling perception vs. outcome proxies |
| **JetBrains Developer Ecosystem Survey 2024-2025** (~24,000 respondents) https://www.jetbrains.com/lp/devecosystem-2024/ | Time saved estimates, company AI policies, adoption rates, years of experience, project types | Cross-validation and organizational context features |
| **DevGPT Dataset** (29,778 conversations) https://www.kaggle.com/datasets/mohamedafouad/devgpt | Interaction patterns, code snippet characteristics, linked GitHub outcomes (commits merged/reverted) | Ground-truth outcome proxy for interaction success |
| **DORA 2025 Report Metrics** | AI Capabilities Model factors (version control practices, platform quality, data ecosystems), team performance indicators | Organizational moderating variables |

---

## Proposed Techniques

### 1. Logistic Regression with Regularization (L1/L2)

- Classify developers into "likely to benefit" vs. "unlikely to benefit" categories based on survey-reported outcomes and observable characteristics
- Use regularization to handle high-dimensional feature space and identify the most predictive factors
- Interpretable coefficients support clear business recommendations

### 2. Random Forest / Gradient Boosting Classification

- Feature importance analysis to rank which developer and organizational characteristics most strongly predict the perception-reality gap
- Handle non-linear relationships and interactions between variables (e.g., experience level × codebase complexity)
- Compare performance against regularized logistic regression baseline

### 3. K-Means / Hierarchical Clustering

- Segment developers into distinct personas based on AI usage patterns, experience profiles, and reported outcomes
- Identify natural groupings that may reveal "AI power users" vs. "AI-slowed developers" vs. "neutral" archetypes
- Support targeted adoption recommendations for different developer segments

---

## Expected Business Value

The analysis will produce actionable recommendations for technology leaders:

- **Targeting**: Which developer profiles should be prioritized for AI tool licenses?
- **ROI Estimation**: What productivity impact should organizations realistically expect by developer segment?
- **Adoption Strategy**: What organizational factors (training, platform maturity, team practices) amplify or diminish AI tool effectiveness?
- **Risk Mitigation**: Which contexts show negative productivity impact, suggesting caution before widespread rollout?

---

## Key Research References

- METR (2025). "Measuring the Impact of Early-2025 AI on Experienced Open-Source Developer Productivity"
- DORA (2025). "Accelerate State of DevOps Report 2025" - Google Cloud
- Stack Overflow (2025). "2025 Developer Survey"
- JetBrains (2025). "State of Developer Ecosystem 2025"
- GitClear (2025). "AI Copilot Code Quality Research 2025"
- Pragmatic Engineer (2025). "Cursor makes developers less effective?"
