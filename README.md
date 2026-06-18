# 🎯 Predictive Lead Intelligence Engine

A machine learning system that scores and prioritizes sales leads using behavioral data — helping sales teams focus on the prospects most likely to convert.

---

## 📌 Overview

In sales, not all leads are equal. This project builds an end-to-end **Lead Scoring Engine** that:

- Ingests raw lead data with behavioral signals (website visits, time spent, activities)
- Engineers meaningful features from that data
- Trains and compares multiple ML models to predict conversion likelihood
- Outputs a **0–100 Lead Score** for every prospect with a Priority Tier (🔥 HOT / 🌤️ WARM / ❄️ COLD)
- Explains model predictions using **SHAP values** so the sales team understands *why* a lead scored the way it did

---

## 🗂️ Dataset

**File:** `Leads X Education.csv`

The dataset contains lead records from an education platform, including:

| Feature Category | Examples |
|---|---|
| Behavioral | `TotalVisits`, `Total Time Spent on Website`, `Page Views Per Visit` |
| Activity | `Last Activity`, `Last Notable Activity` |
| Lead Metadata | `Lead Source`, `Lead Origin`, `Tags`, `Lead Quality` |
| Target | `Converted` (1 = Converted, 0 = Not Converted) |

---

## ⚙️ Project Pipeline

### 1. Data Cleaning
- Replace placeholder `'Select'` values with `NaN`
- Drop identifier columns (`Prospect ID`, `Lead Number`)
- Remove columns with more than **40% missing values**
- Impute remaining nulls (mode for categoricals, 0 for numerics)

### 2. Feature Engineering
- **`Time_per_Visit`** — Average time per session (`Total Time / (TotalVisits + 1)`)
- **`Activity_Intensity`** — Bucket last activity into `High` (SMS Sent, Olark Chat, Approached Upfront) vs `Low` intent signals

### 3. Preprocessing
- One-hot encoding of all categorical features (`pd.get_dummies`)
- 70/30 train-test split
- `StandardScaler` on numeric features
- Class imbalance handled via two strategies:
  - **SMOTE** (synthetic oversampling)
  - **`scale_pos_weight`** in XGBoost (class weighting)

### 4. Model Training & Comparison

| Model | Strategy |
|---|---|
| Logistic Regression | Baseline — trained on SMOTE data |
| XGBoost (Weighted) | `scale_pos_weight` on original data |
| XGBoost (Tuned + SMOTE) | `RandomizedSearchCV` hyperparameter tuning on SMOTE data |

**Evaluation metric:** AUC-ROC Score

### 5. Threshold Optimization
- Plots ROC curve and Precision-Recall trade-off
- Identifies the score threshold needed to **capture ≥80% of all real buyers**

### 6. Explainability (SHAP)
- Uses **TreeSHAP** for fast, accurate feature attribution on the XGBoost model
- Global summary plot: which features matter most across all leads
- Local waterfall plot: why a *specific* lead got its score

### 7. Lead Scoring Output

Every lead gets a score from **0–100** and a business tier:

| Score | Tier | Action |
|---|---|---|
| ≥ 80 | 🔥 HOT (Priority 1) | Call immediately |
| 50–79 | 🌤️ WARM (Priority 2) | Nurture / follow up |
| < 50 | ❄️ COLD | Deprioritize |

---

## 🚀 Live Inference

The notebook includes a **Live Lead Intake Engine** that scores brand-new leads in real time. Feed in a lead's behavioral data and the model instantly outputs a score and verdict:

```
--- 🚀 LIVE LEAD INTAKE ENGINE ---
   Lead_Score           Model_Verdict
0       98.5    Superstar (Immediate Call)
1        4.2         Cold Lead (Ignore)
2       41.8      Hesitant (Follow-up later)
3       87.3    Deep Researcher (High Potential)
4        2.1         Cold Lead (Ignore)
```

---

## 🧰 Tech Stack

| Library | Purpose |
|---|---|
| `pandas`, `numpy` | Data manipulation |
| `scikit-learn` | Preprocessing, Logistic Regression, evaluation |
| `xgboost` | Gradient boosting classifier |
| `imbalanced-learn` | SMOTE oversampling |
| `shap` | Model explainability (TreeSHAP) |
| `matplotlib`, `seaborn` | Visualization |
| `ydata-profiling` | Automated EDA report |

---

## 📁 Repository Structure

```
📦 Predictive-Lead-Intelligence-Engine/
├── dataset/
│   └── Leads X Education.csv
├── PROJECT_SRC_CODE.ipynb   # Main notebook
└── README.md
```

---

## 🏃 Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/predictive-lead-intelligence-engine.git
   cd predictive-lead-intelligence-engine
   ```

2. **Install dependencies**
   ```bash
   pip install pandas numpy scikit-learn xgboost imbalanced-learn shap matplotlib seaborn ydata-profiling
   ```

3. **Update the dataset path** in the notebook:
   ```python
   ed = pd.read_csv('dataset/Leads X Education.csv')
   ```

4. **Run the notebook** top-to-bottom in Jupyter or VS Code.

---

## 📊 Key Results

- The **Tuned XGBoost (SMOTE)** model achieved the highest AUC-ROC score among all three models.
- SHAP analysis revealed that **Total Time Spent on Website**, **SMS Sent activity**, and **TotalVisits** are the strongest predictors of conversion.
- Setting the threshold at the model's recommended score captures **≥80% of all real buyers** while minimizing wasted sales calls.

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you'd like to change.

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).