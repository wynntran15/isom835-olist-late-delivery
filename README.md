# Will this order arrive late? Predicting late deliveries at Olist

**ISOM 835 Predictive Analytics & Machine Learning · Suffolk University · Final project · Wynn Tran (solo) · December 2026**

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wynntran15/isom835-olist-late-delivery/blob/main/WynnTran_notebook.ipynb)

## Summary
Olist, a large Brazilian online marketplace, promises every customer a delivery date at checkout. About 7% of orders miss it, and a late order averages **2.3 stars** in reviews against **4.3** for an on-time one. This project predicts, on the day an order's payment is approved, whether it will arrive late, and turns that prediction into a decision for Olist's **logistics manager**:

> **Send a proactive delay message (R$0.50) to every order the model rates at 5% risk or more, and do not pay for express shipping.** On the test months this reaches 53% of late orders and is worth about **+R$136 per week** at this data's volume (about R$920 per week per 10,000 weekly orders), under stated assumptions. Messaging every order, or the same number of random orders, loses money.

![Model comparison](visualizations/02_model_comparison.png)

## Objectives
1. Frame a real question: one order, scored at payment approval; target = delivered after the promised date; horizon 2–4 weeks.
2. Build a leak-proof pipeline using only facts known at approval, validated the way it would be used (train on the past, test on later months).
3. Beat the obvious baselines (random pick, a rule of thumb, logistic regression).
4. Turn scores into a decision with a number, with the assumptions stated.
5. Show why the model can be trusted, and where it cannot: SHAP explanations, calibration, sliced errors, feature removal, and a model card.

## Dataset
- **Source:** [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (also on [Olist's GitHub](https://github.com/olist/work-at-olist-data)); the notebook loads it from GitHub, no login needed.
- **Rows:** 96,456 delivered orders, Sep 2016 – Aug 2018, from 7 joined tables (orders, items, products, sellers, customers, payments, geolocation).
- **Features (23):** promised days, freight, value, weight, volume, category, payment, purchase month/weekday/hour, customer and seller state, seller–customer distance, and each seller's past late rate (counting only deliveries finished before the order).
- **Leaks removed:** carrier hand-off date, actual delivery date, order status, all review fields.
- **Split:** train up to Mar 2018 (64,306 orders, 8.0% late) · April left out as a gap · test May–Aug 2018 (25,352 orders, 4.4% late).

## Results (test months, opened once)
| Model | PR-AUC | Riskiest 10%: share really late |
|---|---|---|
| Random pick (no model) | 0.044 | 4.4% |
| Rule: crosses state lines | 0.042 | 3.6% |
| Logistic regression | 0.087 | 9.4% |
| **Tuned gradient boosting** | **0.090** | **11.0%** |

| Decision policy (per week, ~1,480 orders) | Net value |
|---|---|
| Do nothing (today) | R$0 |
| Message every order | −R$89 |
| **Message orders with model risk ≥ 5%** | **+R$136** |
| Express-ship the riskiest 10% | −R$1,891 |

**Trust:** probabilities are honest (predicts 4.1% late, 4.4% real). Removing *promised days* drops the riskiest-10% hit rate from 11.0% to 6.8%; removing *purchase month* drops it to 8.9%. Weakest slice: customers in the South (68% of their late orders get no message). Full model card at the end of the notebook.

| | |
|---|---|
| ![Profit curve](visualizations/04_profit_curve.png) | ![SHAP case](visualizations/05_shap_case1_late.png) |
| ![Calibration](visualizations/03_calibration.png) | ![Missed by region](visualizations/10_missed_by_region.png) |

## Tools
Python 3 · pandas · NumPy · scikit-learn (ColumnTransformer, Pipeline, HistGradientBoostingClassifier, TimeSeriesSplit, RandomizedSearchCV, CalibratedClassifierCV) · SHAP · matplotlib · Google Colab

## How to run
1. Click **Open in Colab** above (or upload `WynnTran_notebook.ipynb` to [colab.research.google.com](https://colab.research.google.com)).
2. **Runtime → Run all.** It takes about 3 minutes; the first cell installs SHAP, and the data downloads automatically.
3. Figures are written to `visualizations/`.

To run locally: `pip install pandas numpy scikit-learn shap matplotlib jupyter`, then open the notebook.

## Repository contents
| File | What it is |
|---|---|
| `WynnTran_notebook.ipynb` | Full analysis, runs top to bottom with outputs |
| `WynnTran_memo.pdf` | Two-page decision memo to Olist's logistics manager |
| `WynnTran_presentation.pdf` | Final presentation slides |
| `visualizations/` | All figures from the notebook |

## AI disclosure
I used Claude (Anthropic) to help build the notebook, memo and slides. I reviewed the data split, the leak list, the evaluation metric, the baselines and the cost assumptions myself.
