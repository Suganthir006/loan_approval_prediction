# Presentation & Viva Guide – Loan Approval Prediction

**Total Marks Mapping (Julia CIA Assessment-1)**

| Criterion | Marks | Covered In |
|-----------|-------|------------|
| Problem Identification | 10 | README + this file |
| Dataset & Preprocessing | 15 | train_pipeline.py + README |
| EDA & Visualization | 10 | static/*.png + train_pipeline.py |
| ML Algorithm Implementation | 20 | 6 models in train_pipeline.py |
| Model Evaluation | 10 | metrics, CM, ROC, report |
| Model Improvement | 10 | GridSearchCV on XGBoost |
| Application / UI | 10 | Streamlit app.py |
| GitHub Repository | 5 | Full repo structure + README |
| Deployment | 5 | render.yaml + Procfile |
| Presentation & Viva | 5 | This document |

---

## 1. Problem Identification (Suggested Slide / Talking Points)

- **Domain**: FinTech / Credit Risk
- **Problem**: Binary classification – predict Loan Status (Approved=1 / Rejected=0)
- **Why it matters**: Reduce defaults, speed up underwriting, improve consistency
- **Success metrics**: High F1 (balance Precision & Recall), high ROC-AUC

## 2. Dataset Snapshot

- 45,000 rows × 14 columns
- Target distribution: ~78% Rejected, ~22% Approved (imbalanced)
- Zero missing values, zero exact duplicates
- Notable columns: Credit_Score, Loan_percentage, Person_Income, Previous_Loan

## 3. Preprocessing Highlights

- Fixed typo: `Home Onwership` → `Home_Ownership`
- Removed 10 unrealistic outliers (Age > 100 or Experience > 60)
- Label Encoding for 5 categorical features
- StandardScaler for numerical features (used by LR & KNN)
- Stratified 80/20 split

## 4. EDA Key Insights

- Credit Score is strongly associated with approval
- Higher Loan % of income → higher rejection risk
- Home owners / mortgage holders show different patterns than renters
- Loan Intent (especially certain categories) influences outcome

## 5. Models Implemented

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting
5. K-Nearest Neighbors
6. XGBoost  ← best baseline

## 6. Evaluation Results (Test Set)

**Tuned XGBoost**
- Accuracy  : 93.59%
- Precision : 89.68%
- Recall    : 80.40%
- F1-Score  : 84.79%
- ROC-AUC   : 97.87%

## 7. Model Improvement

- GridSearchCV with Stratified 3-fold CV
- Optimised: n_estimators, max_depth, learning_rate, subsample, colsample_bytree
- Clear lift over untuned XGBoost

## 8. Application / UI

- Streamlit form with all input fields
- Instant prediction + confidence + probability chart
- Sidebar shows live model metrics

## 9. Deployment

- Fully configured for **Render** (render.yaml + Procfile)
- Also works on Streamlit Cloud / local

## 10. Possible Viva Questions & Answers

**Q: Why XGBoost over Random Forest?**  
A: Slightly higher F1 and ROC-AUC; better handling of feature interactions; faster inference after tuning.

**Q: How did you handle class imbalance?**  
A: Stratified split + F1 as primary optimisation metric. (Further options: SMOTE, class_weight – can be mentioned as future work.)

**Q: What is Loan_percentage?**  
A: Loan Amount divided by Person Income – a strong risk indicator.

**Q: Why remove Age=144 / Experience=125?**  
A: Clearly data-entry errors; kept realistic ranges for better generalisation.

**Q: Can the model be explained to a loan officer?**  
A: Feature importance plot is available; SHAP values can be added for local explanations.

**Q: Limitations?**  
A: Class imbalance, no external credit bureau data, possible concept drift over time, limited demographic features.

---

**Demo Flow (2–3 min)**
1. Open Streamlit app
2. Fill sample values (high credit score, low loan %, stable income)
3. Show “Approved” result with high confidence
4. Change to low credit score / high loan % → show “Rejected”
5. Briefly show feature importance or confusion matrix from static/
