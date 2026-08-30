# Loan Approval Prediction System

End-to-end Machine Learning project that predicts whether a loan application will be **Approved** or **Rejected**.

Built for **Julia CIA Assessment-1** using a real 45,000-row loan dataset.

---

## Problem Statement

Financial institutions need fast, consistent, and accurate credit decisions.  
This project builds a binary classification model that predicts **Loan Status** (1 = Approved, 0 = Rejected) from applicant demographics, income, credit history, and loan details.

---

## Dataset

**File:** `data/loan_data_new.csv`  
**Rows:** 45,000 | **Columns:** 14 | **Missing values:** 0 | **Duplicates:** 0

| Column | Type | Description |
|--------|------|-------------|
| Age | Numerical | Applicant age |
| Gender | Categorical | male / female |
| Education | Categorical | High School, Associate, Bachelor, Master, Doctorate |
| Person Income | Numerical | Annual income |
| Employee Experience | Numerical | Years of work experience |
| Home Ownership | Categorical | RENT, OWN, MORTGAGE, OTHER |
| Loan Amount | Numerical | Requested amount |
| Loan Intent | Categorical | PERSONAL, EDUCATION, MEDICAL, VENTURE, HOMEIMPROVEMENT, DEBTCONSOLIDATION |
| Loan interest Rate | Numerical | Interest rate (%) |
| Loan percentage | Numerical | Loan amount / income ratio |
| Credit History | Numerical | Length of credit history (years) |
| Credit Score | Numerical | Credit score |
| Previous Loan | Categorical | Yes / No |
| **Loan Status** | Target | 0 = Rejected, 1 = Approved |

---

## Project Structure

```
loan-approval-prediction/
├── app.py                      # Streamlit web application
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── Procfile                    # Render / Heroku process file
├── render.yaml                 # Render Blueprint
├── runtime.txt
├── PRESENTATION_VIVA.md        # Viva & presentation notes
├── data/
│   └── loan_data_new.csv
├── models/
│   ├── loan_approval_artifacts.pkl   # Model + encoders + scaler
│   ├── best_model.pkl
│   ├── baseline_results.csv
│   └── classification_report.txt
├── static/                     # EDA & evaluation plots
│   ├── target_distribution.png
│   ├── correlation_heatmap.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── feature_importance.png
│   └── ...
├── src/
│   └── train_pipeline.py       # Full training + EDA + tuning pipeline
└── notebooks/
    └── .gitkeep
```

---

## Setup & Run

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/loan-approval-prediction.git
cd loan-approval-prediction
```

### 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the web app
```bash
streamlit run app.py
```

### 5. (Optional) Re-train the model
```bash
python src/train_pipeline.py
```

---

## Model Performance

Six algorithms were compared. **Tuned XGBoost** is the final model.

| Model | Accuracy | F1-Score | ROC-AUC |
|-------|----------|----------|---------|
| **XGBoost (tuned)** | **93.59%** | **84.79%** | **97.87%** |
| Random Forest | 92.68% | 82.28% | 97.27% |
| Gradient Boosting | 92.28% | 81.36% | 97.05% |
| Decision Tree | 89.41% | 76.31% | 84.89% |
| Logistic Regression | 89.24% | 75.46% | 94.91% |
| K-Nearest Neighbors | 88.92% | 73.18% | 91.35% |

**Hyperparameter tuning:** GridSearchCV (3-fold Stratified CV, F1 scoring)  
**Best params:** `n_estimators=200, max_depth=7, learning_rate=0.1, subsample=1.0, colsample_bytree=0.8`

---

## Features

- Complete preprocessing pipeline (outlier handling, encoding, scaling)
- Exploratory Data Analysis with saved plots
- Six classification models + hyperparameter tuning
- Streamlit form-based UI with confidence scores
- Ready for deployment on **Render**

---

## Deployment (Render)

1. Push this repository to GitHub.
2. On [Render](https://render.com) → **New → Blueprint** (uses `render.yaml`)  
   **or** create a **Web Service** and set:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`

---

## Assessment Criteria Coverage

| Criterion | Status |
|-----------|--------|
| Problem Identification | ✅ |
| Dataset & Preprocessing | ✅ |
| EDA & Visualization | ✅ |
| ML Algorithm Implementation | ✅ |
| Model Evaluation | ✅ |
| Model Improvement | ✅ |
| Application / UI | ✅ |
| GitHub Repository | ✅ |
| Deployment | ✅ |
| Presentation & Viva | ✅ (see `PRESENTATION_VIVA.md`) |

---

## License

MIT License – see [LICENSE](LICENSE)
