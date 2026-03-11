# Final Project Report

## Supervised Machine Learning Classification

Prepared for: Final Assignment Submission  
Date: March 11, 2026

## 1. Executive Summary

This analysis predicts whether a tumor is malignant or benign using diagnostic measurements from breast cancer cell nuclei. Three supervised classification models were developed and compared: Logistic Regression, Random Forest, and Support Vector Machine (RBF kernel). The selected model was **Logistic Regression** because it delivered top-tier predictive performance (tied best F1 and highest ROC-AUC) with strong interpretability for risk-focused decision support.

Key business/clinical value:
- Improves consistency in triage support for suspicious findings.
- Prioritizes high recall for malignant cases to reduce missed high-risk observations.
- Provides explainable feature signals to support model trust and communication with stakeholders.

## 2. Data Description

### 2.1 Dataset Source
- Source: Scikit-learn built-in dataset, Breast Cancer Wisconsin Diagnostic.
- Context: Real-world diagnostic classification problem.
- Sample size: 569 records.

### 2.2 Target Variable
- Target class: `malignant` vs `benign`.
- Type: Binary categorical outcome.

### 2.3 Features
- 30 numeric predictor variables derived from digitized image measurements of cell nuclei.
- Examples: radius, texture, perimeter, area, smoothness, compactness, concavity.
- Class distribution: 357 benign, 212 malignant.

### 2.4 Relevance to Objective
The dataset is directly aligned to a high-impact classification task where classification errors have unequal costs. Missing malignant cases is costlier than false alarms, so model evaluation prioritizes recall and F1 alongside accuracy.

## 3. Project Objective

The main objective is to identify and justify the best supervised classification model for predicting tumor diagnosis, balancing predictive performance, robustness, and interpretability to support decision-making by senior stakeholders.

## 4. Data Preparation and Analytical Approach

### 4.1 Data Exploration
- Checked dataset shape, class distribution, and feature structure.
- Reviewed class balance to ensure suitable train/test stratification.

### 4.2 Preprocessing Steps
- Missing values: median imputation.
- Scaling: standardization for all numeric features.
- Split strategy: stratified train-test split (80/20) with a fixed random seed.

### 4.3 Models Evaluated
1. Logistic Regression (baseline linear classifier)
2. Random Forest (nonlinear tree ensemble)
3. Support Vector Machine, RBF kernel (margin-based nonlinear model)

### 4.4 Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

These metrics were selected to balance overall correctness with error sensitivity, especially for malignant-case detection.

## 5. Model Comparison and Selection

Model comparison (test set):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9825 | 0.9861 | 0.9861 | 0.9861 | 0.9954 |
| Random Forest | 0.9474 | 0.9583 | 0.9583 | 0.9583 | 0.9940 |
| SVM (RBF) | 0.9825 | 0.9861 | 0.9861 | 0.9861 | 0.9950 |

### 5.1 Final Model Choice
Selected model: **Logistic Regression**

### 5.2 Justification
- Performance: Achieved tied-best F1 (0.9861) and the highest ROC-AUC (0.9954).
- Stakeholder alignment: Supports reliable classification outcomes in a risk-sensitive context.
- Practicality: Offers high interpretability through coefficients, making decisions easier to explain to non-technical stakeholders.

## 6. Key Findings and Insights

Feature-importance output files can be used to summarize the most influential predictors:
- `outputs/feature_importance_logistic.csv` or
- `outputs/feature_importance_random_forest.csv`

Stakeholder-facing insights (example framing):
- The most influential predictors include worst texture, radius error, worst concave points, worst area, and worst radius.
- Prediction patterns show malignant cases are associated with higher values on selected morphology features.
- The model can help prioritize cases for expert review while maintaining a transparent decision rationale.

Performance interpretation:
- The final model correctly classified 98.25% of test samples.
- Recall of 98.61% indicates very strong sensitivity for identifying positive-class cases.
- High ROC-AUC (99.54%) indicates robust discrimination ability across thresholds.

## 7. Limitations and Future Work

### 7.1 Current Limitations
- Dataset size is moderate and may limit generalization to broader populations.
- Potential class imbalance effects may still influence threshold behavior.
- Evaluation used a single train-test split; results may vary across different samples.

### 7.2 Improvement Plan
- Add cross-validation and confidence intervals on metrics.
- Tune hyperparameters with grid/random search.
- Test threshold optimization based on risk tolerance.
- Incorporate external validation data for generalization testing.
- Explore calibration methods and additional explainability techniques (e.g., SHAP).

## 8. Conclusion

This project compared multiple supervised classification approaches and selected a final model aligned to both predictive quality and stakeholder requirements. The final solution supports the project objective by providing strong classification performance with interpretable patterns that can inform real-world decision-making.

---

## Appendix: Evidence Files
- `classification_analysis.py`
- `outputs/model_comparison.csv`
- `outputs/dataset_summary.json`
- `outputs/model_details.json`
- `outputs/feature_importance_*.csv`
