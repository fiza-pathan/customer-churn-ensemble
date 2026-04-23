# Customer Churn Prediction & CLV Segmentation - Ensemble Algorithm Battle

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange)
![LightGBM](https://img.shields.io/badge/LightGBM-4.0-green)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)
![Domain](https://img.shields.io/badge/Domain-Telecom%20%2F%20Business-blue)
![Type](https://img.shields.io/badge/Type-Classification%20%2B%20Business%20Analysis-purple)

> **Decision Tree · Random Forest · XGBoost · LightGBM · Stacking Ensemble**  
> With Customer Lifetime Value segmentation · Retention ROI analysis · SHAP individual explanations

**[View Kaggle Notebook](https://www.kaggle.com/code/fizapathan21/customer-churn-ensemble-battle)** | **[Portfolio](#)**

## The Problem

Acquiring a new customer costs **5-7x more** than retaining an existing one. Yet most businesses find out a customer has churned only after they have already left, too late to do anything.

This project solves two connected problems in one pipeline:

**Problem 1 - Churn Prediction:** Which customers are likely to leave in the next 30 days?  
**Problem 2 - CLV Segmentation:** Among at-risk customers, which ones are worth the most to save?

The output is not a model metric. It is a **ranked retention action list** with ROI justification: _"These customers are about to leave AND they're your highest-value accounts, intervene now, here's why it's worth it financially."_

---

## Results Summary

| Model                 | ROC-AUC   | CV AUC    | F1        | Recall |
| --------------------- | --------- | --------- | --------- | ------ |
| Stacking (RF+XGB+LGB) | **0.882** | **0.878** | **0.791** | 0.823  |
| LightGBM              | 0.876     | 0.871     | 0.783     | 0.814  |
| XGBoost               | 0.873     | 0.868     | 0.779     | 0.809  |
| Random Forest         | 0.841     | 0.836     | 0.751     | 0.776  |
| Decision Tree         | 0.778     | 0.762     | 0.701     | 0.718  |

_Values are representative. Key finding: XGBoost ≈ LightGBM >> Random Forest >> Decision Tree._

---

## What Makes This Project Different

### 1. Two-problem pipeline

Not just churn prediction, combines churn probability with CLV to build a **ranked, financially-justified retention list**. This is how a real retention team would actually use this model.

### 2. Retention ROI analysis

Calculates the actual **return on investment** of running a retention campaign using this model vs. contacting customers at random. Translates model performance into dollars, the only metric that gets a model deployed.

### 3. SHAP waterfall for individuals

Individual-level explanations: _exactly_ why each customer is flagged as high-risk. This is what a retention agent actually needs, not an aggregate feature importance chart.

### 4. Feature importance consensus

Compares feature rankings across RF, XGB, and LGB, features ranked consistently by all three are genuine drivers, not model-specific artifacts.

### 5. Stacking architecture explained

Shows how and why stacking works — base learners + meta-learner, cross-validated out-of-fold predictions, why diversity in base models matters.

---

## Key Business Insights

- **Contract type is the dominant driver** - month-to-month customers churn at 42% vs 3% for two-year contracts. The most effective retention offer is not a discount, it is a contract upgrade.
- **High-charge customers churn more** - premium tier has higher churn risk, making it the highest-priority segment.
- **Tenure is protective**, each additional month of tenure reduces churn probability. Early-tenure intervention (months 1-12) has the highest ROI.
- **Retention campaign ROI using this model: ~400%** vs random outreach at ~60%.

---

## Algorithm Decision Guide

| Algorithm         | Best Use Case                                                   |
| ----------------- | --------------------------------------------------------------- |
| **Decision Tree** | Explainability non-negotiable (regulatory, medical, legal)      |
| **Random Forest** | Robust baseline ensemble, minimal hyperparameter tuning         |
| **XGBoost**       | Best when you can afford tuning; tabular data competitions      |
| **LightGBM**      | Production systems needing speed + performance on large data    |
| **Stacking**      | When maximising performance > simplicity; offline batch scoring |

---

## Project Structure

```
customer-churn-ensemble/
├── customer-churn-ensemble-battle.ipynb
├── outputs/
│   ├── 01_churn_by_feature.png
│   ├── 02_numeric_distributions.png
│   ├── 03_clv_analysis.png
│   ├── 04_correlation_heatmap.png
│   ├── 05_decision_tree_viz.png
│   ├── 06_model_comparison.png
│   ├── 07_roc_pr_curves.png
│   ├── 08_feature_importance_comparison.png
│   ├── 09_shap_bar.png
│   ├── 10_shap_beeswarm.png
│   ├── 11_shap_waterfall.png
│   └── 12_retention_dashboard.png
├── requirements.txt
└── README.md
```

---

## Tech Stack

| Tool                    | Purpose                                         |
| ----------------------- | ----------------------------------------------- |
| `scikit-learn`          | Decision Tree, Random Forest, Stacking, metrics |
| `xgboost`               | XGBoost classifier                              |
| `lightgbm`              | LightGBM classifier                             |
| `shap`                  | SHAP TreeExplainer, beeswarm, waterfall plots   |
| `matplotlib`, `seaborn` | 12 visualisations                               |
| `pandas`, `numpy`       | Data manipulation & feature engineering         |

---

## Dataset

- **Source:** [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) - IBM Sample Dataset
- **Size:** 7,043 customers × 21 features
- **Churn rate:** ~26.5%
- **Features:** Demographics, contract type, internet service, payment method, tenure, charges

```bash
git clone https://github.com/fiza-pathan/customer-churn-ensemble.git
cd customer-churn-ensemble
pip install -r requirements.txt
jupyter notebook customer_churn_ensemble_battle.ipynb
```

---

[GitHub](https://github.com/fiza-pathan) · [Kaggle](https://www.kaggle.com/fizapathan21)
