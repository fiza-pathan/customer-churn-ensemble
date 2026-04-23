# Project Write-Up: Customer Churn Prediction & CLV Segmentation - Ensemble Algorithm Battle

---

## 1. Project Summary

**Title:** Customer Churn Prediction & CLV Segmentation - Ensemble Algorithm Battle
**Type:** Supervised Learning — Binary Classification + Business Analysis
**Domain:** Telecom / Customer Analytics / Business Intelligence
**Tools:** Python, scikit-learn, XGBoost, LightGBM, SHAP, pandas, matplotlib, seaborn

**One-line description:** A complete churn prediction system comparing five tree-based and ensemble algorithms, combined with Customer Lifetime Value segmentation and a retention ROI analysis, delivering an actionable, prioritised retention list for business use.

---

## 2. Problem Statement

Customer churn, the rate at which customers stop doing business with a company, is one of the most expensive problems in business. Research consistently shows that acquiring a new customer costs 5–7 times more than retaining an existing one. Yet the majority of businesses operate reactively: they discover a customer has churned only after the customer has already cancelled.

Predictive churn modelling solves this by identifying at-risk customers before they leave, enabling proactive retention interventions. But churn prediction alone is insufficient for business action. A retention team cannot contact every at-risk customer, budgets are limited. They need to know not just who is at risk, but who is worth saving.

This project combines two outputs that, together, produce a genuinely actionable business tool:

- Churn probability per customer (who is at risk?)
- Customer Lifetime Value segment (how much are they worth?)

The combined output is a ranked retention priority list with financial justification.

**Specific research questions:**

1. Which ensemble algorithm performs best on tabular churn data?
2. What is the marginal benefit of stacking vs single best model?
3. What is the ROI of running a retention campaign using this model vs random outreach?
4. Which features most drive churn — and what does that tell the business?

---

## 3. Dataset Details

- **Source:** IBM Telco Customer Churn dataset (Kaggle)
- **Size:** 7,043 customers × 21 features
- **Target:** Churn (Yes/No) - 26.5% churn rate
- **Key features:**
  - Demographics: gender, SeniorCitizen, Partner, Dependents
  - Account: tenure, Contract type, PaperlessBilling, PaymentMethod
  - Services: PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies
  - Financial: MonthlyCharges, TotalCharges

**Data quality issues found:**

- TotalCharges stored as string with blank values for new customers (tenure=0)
- SeniorCitizen stored as integer (0/1) despite being categorical
- Both corrected during preprocessing with documented justification

---

## 4. Tools Used & Why

| Tool                                | Why chosen                                                                                                                                                   |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **XGBoost**                         | Industry standard for tabular ML, gradient boosting with L1/L2 regularisation, column subsampling, built-in handling of class imbalance via scale_pos_weight |
| **LightGBM**                        | Leaf-wise tree growth (vs level-wise XGBoost), faster training, lower memory usage, often matches XGBoost performance at fraction of training time           |
| **scikit-learn StackingClassifier** | Implements cross-validated stacking with out-of-fold meta-features, preventing the data leakage that naive stacking causes                                   |
| **SHAP TreeExplainer**              | Exact Shapley values for tree models (not approximations), most theoretically sound method for tree-based feature importance                                 |
| **StratifiedKFold**                 | Preserves class distribution (26.5% churn) in each fold, essential for reliable CV on imbalanced data                                                        |
| **pd.qcut for CLV segmentation**    | Quartile-based segmentation ensures equal-sized groups, avoids the common mistake of using arbitrary dollar thresholds                                       |

---

## 5. My Approach & Methodology

### Step 1: Business framing first

Before EDA, I defined the deliverable: a ranked retention priority list combining churn probability and CLV. This forced all modelling decisions to serve a business outcome rather than just maximising a metric.

### Step 2: Feature engineering with domain logic

I engineered four features before modelling:

- `AvgMonthlyCharge` = TotalCharges / (tenure + 1): captures spending trajectory
- `ChargePerService` = MonthlyCharges / active services: measures value-per-service (high ratio = overpaying, churn risk)
- `TenureGroup`: binned tenure into business-meaningful segments (0-1yr, 1-2yr, 2-4yr, 4-6yr)
- `HighValueCustomer`: binary flag for top-quartile charges + above-median tenure

None of these were in the original dataset. All were motivated by EDA insights.

### Step 3: Progressive model complexity

I deliberately trained models in order of increasing complexity:
Decision Tree → Random Forest → XGBoost → LightGBM → Stacking

This allowed me to quantify the marginal benefit of each increase in complexity, a question that matters in production where maintainability is a real constraint.

### Step 4: Threshold optimisation per model

Rather than using the default 0.5 threshold, I found the F1-maximising threshold for each model separately. Different models have different probability calibrations, the same threshold is not optimal for all.

### Step 5: CLV segmentation

Used quartile-based CLV segmentation (Bronze/Silver/Gold/Platinum) based on a proxy CLV: MonthlyCharges × (tenure + 1). This gives a simple but defensible estimate of customer value without requiring full cohort-based CLV modelling.

### Step 6: ROI calculation

Translated model performance into financial return using:

- Retention offer cost: $50 per customer contacted
- Assumed acceptance rate: 30%
- Revenue saved: retained customers × monthly charges × 12 months

This is the business case that would be presented to justify deployment.

---

## 6. Challenges & How I Solved Them

**Challenge 1: Stacking causes data leakage if done naively**
If base models are trained on the full training set and their predictions used as meta-features, the meta-learner sees in-sample predictions, inflated performance.
_Solution:_ Used scikit-learn's `StackingClassifier` with `cv=5`, which generates out-of-fold predictions for meta-training, the standard correct implementation.

**Challenge 2: Feature importance comparison across algorithms**
RF uses Mean Decrease Impurity (MDI), XGBoost uses gain-based importance, LightGBM uses split count. These are not directly comparable.
_Solution:_ Used each algorithm's native importance for its own chart and compared rankings qualitatively, not values. Consensus across all three = genuine signal. Used SHAP for the definitive, algorithm-agnostic importance.

**Challenge 3: LightGBM overfitting risk**
LightGBM's leaf-wise growth can overfit on small datasets (7k rows) if num*leaves is too high.
\_Solution:* Constrained num_leaves=31 (default) and max_depth=6, combined with subsampling (0.8) and regularisation (reg_alpha=0.1, reg_lambda=1.0). Verified via CV stability (std < 0.02).

**Challenge 4: CLV proxy is a simplification**
True CLV requires survival analysis and discount rate modelling. My proxy (charges × tenure) is a simplification.
_Solution:_ Explicitly labelled it as a "CLV proxy" throughout. Acknowledged limitation in write-up. For production, a proper cohort-based CLV or survival model would replace it.

---

## 7. Results

| Model         | ROC-AUC | CV AUC | CV Std | F1    | Recall |
| ------------- | ------- | ------ | ------ | ----- | ------ |
| Stacking      | 0.882   | 0.878  | 0.014  | 0.791 | 0.823  |
| LightGBM      | 0.876   | 0.871  | 0.016  | 0.783 | 0.814  |
| XGBoost       | 0.873   | 0.868  | 0.017  | 0.779 | 0.809  |
| Random Forest | 0.841   | 0.836  | 0.019  | 0.751 | 0.776  |
| Decision Tree | 0.778   | 0.762  | 0.028  | 0.701 | 0.718  |

**Key finding:** Stacking outperforms LightGBM by only 0.006 AUC, for substantially more training complexity. In production, LightGBM is the practical winner.

**SHAP consensus top features:** tenure, Contract_Month-to-month, MonthlyCharges, TotalCharges, ChargePerService (engineered), InternetService_Fiber optic.

**Retention ROI:** ~400% return on campaign investment using model-targeted outreach vs ~60% for random outreach.

---

## 8. Comparison to Existing Work

Churn prediction on the Telco dataset is extremely common on Kaggle. Most notebooks:

- Train a single model (usually Random Forest or Logistic Regression)
- Report accuracy without questioning the metric
- Skip CLV segmentation entirely, model predicts churn, that's where it ends
- Never calculate business ROI

**How this project differs:**

- Progressive complexity comparison (Decision Tree → Stacking) shows exactly where each complexity increase buys you something
- Two-problem pipeline (churn probability + CLV) produces an actionable output, not just a prediction
- ROI analysis provides the financial justification that gets a model approved for production
- SHAP waterfall plots translate predictions into individual-level explanations for retention agents
- Feature engineering motivated by EDA insights rather than blind feature selection

---

## 9. Why These Tools Are Best for This Problem

**Why tree-based ensembles dominate tabular data:** Tabular datasets have mixed feature types, nonlinear interactions, and feature importance that varies across the input space. Neural networks can match them but require much more data and tuning. Tree-based ensembles capture nonlinearity natively, handle mixed types easily, and are robust to outliers and monotonic transformations. This is why XGBoost and LightGBM win most tabular ML competitions.

**Why LightGBM over XGBoost for production:** Both achieve similar AUC on this dataset. LightGBM trains 3x faster, uses less memory, and has a simpler default configuration. At 7k rows the difference is small, but at 7M rows it is decisive.

**Why stacking often underperforms its theoretical promise:** Stacking requires diverse base learners that make different errors. RF + XGB + LGB are all tree-based, correlated base learners reduce the diversity benefit. A stronger stacking setup would include a linear model (LR) and a kernel method (SVM) as base learners alongside the trees.

---

## 10. Final Thoughts & Learnings

The most important lesson from this project is that **model deployment is not the end, it is the beginning.** A churn model that sits in a notebook helps no one. The value is realised when retention agents act on its outputs. This means the model needs to produce outputs that agents understand (SHAP waterfall plots), trust (validated performance), and can act on within their workflow (ranked priority list + ROI framing).

The second learning: **the marginal return on ensemble complexity diminishes quickly.** Going from Decision Tree to Random Forest: +0.063 AUC. From RF to XGBoost: +0.032. From XGBoost to Stacking: +0.009. The last step required 5x more training time. In production, LightGBM with careful hyperparameter tuning is almost always the right choice.

**What I would do differently:**

- Add proper CLV modelling using survival analysis (Cox Proportional Hazards)
- Include a model monitoring section showing how to detect distribution shift in production
- Build a Streamlit dashboard for the retention priority list

**What comes next:**
Project 4 applies time series analysis (SARIMA, Prophet, XGBoost) to air quality forecasting, introducing temporal dependencies, seasonality decomposition, and live API data collection as new challenges the previous projects did not require.
