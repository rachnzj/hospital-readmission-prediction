# hospital-readmission-prediction
Exploring ML classification methods to predict 30-day hospital readmission

## 1. Project Overview
30-day hospital readmission rate is an important indicator of healthcare quality, continuity of care and resource utilisation. Patients with diabetes may require complex ongoing care because of their chronic condition, medication requirements and potential comorbidities. Following hospital discharge, inadequate disease management, medication issues, complications and insufficient follow-up may contribute to subsequent hospitalisation.
Traditional discharge planning may not consistently identify patients who are at elevated risk of readmission.

Machine learning offers an opportunity to analyse historical hospital admission data, identify patterns associated with readmission and estimate the probability that an individual patient will be readmitted.
These predictions could potentially support healthcare institutions in identifying patients who may benefit from enhanced discharge planning and post-discharge interventions.

Project Objectives
- Develop classification models (specifically Logistic regression, Random Forest and Gradient Boosted Classifers) to identify patients at risk of 30-day hospital readmission.
- Balance precision and recall in a highly imbalanced classification setting.
- Investigate the predictive contribution of patient characteristics and healthcare utilisation.
- Evaluate probability calibration and potential operational usefulness.
- Select a suitable model by balancing predictive performance, interpretability and model complexity.

## 2. Dataset
The project uses the Diabetes 130-US Hospitals for Years 1999–2008 dataset from the UCI Machine Learning Repository.
Only the first recorded encounter for each patient was retained to avoid repeated-patient dependence.

## 3. Methodology
a) Data Cleaning and Feature Engineering
- Missing value treatment and categorical consolidation.
- Exploratory data analysis and feature redundancy assessment.
- Engineering of binary and log-transformed healthcare utilisation variables (Right skewed and mass of zeroes)
- Construction of reusable preprocessing and modelling pipelines.

b) Model Development

Three classification algorithms were investigated:
- Logistic Regression (LR)
- Random Forest (RF)
- Gradient Boosting Classifier (GBC)

Hyperparameter optimisation was conducted using five-fold stratified cross-validation, with Average Precision as the primary optimisation metric.
Classification thresholds were optimised using out-of-fold predictions to maximise F1 score.

c) Model Evaluation

Models were assessed across multiple dimensions:
- Discrimination: Average Precision and ROC-AUC.
- Classification: Precision, recall, F1 score and accuracy.
- Probability prediction quality: Brier score and calibration curves.
- Operational usefulness: Confusion matrices and potential intervention workload.
- Interpretability and model complexity.

d) Model Interpretation

Both inherent and post-hoc interpretation techniques were employed:

feature importance:
  - (post-hoc) Impurity-based feature importance for RF and GBC
  - (post-hoc) Individual and grouped permutation importance.

feature effects:
  - Logistic Regression coefficients and odds ratios.
  - (post-hoc) Partial Dependence Plots (PDP).

heterogeneity & individual effects:
  - (supplmentary) Individual Conditional Expectation (ICE) plots.
  - (supplmentary) SHAP analysis.

e) Supplementary Experiments
- Class Imbalance techniques: Class weighting, random undersampling and random oversampling for LR
- Calibration: Sigmoid and Isotonic probability calibration for RF

## 4. Key Findings
a) Predictive Performance
- Gradient Boosting achieved the highest observed test Average Precision, F1 score and recall. However, increasing model complexity yielded relatively small observed improvements over Logistic Regression.

b) Feature Importance and Model Interpretation
- Previous inpatient utilisation and discharge destination consistently emerged as important predictors.
- Greater previous inpatient utilisation was generally associated with higher predicted readmission risk.
- Individual-level interpretation revealed heterogeneous changes in predicted probability across patients.
- NOTE: These findings describe model behaviour and should not be interpreted as causal relationships.

c) Class Imbalance techniques
- Class weighting, random undersampling and random oversampling did not demonstrate meaningful observed improvements in Logistic Regression's discriminatory performance.

d) Probability Calibration
- The original Random Forest systematically overestimated readmission probabilities hence i applied probability calibration.
- All three final candidate models subsequently achieved similar Brier scores, outperforming the naive prevalence baseline. However, Sigmoid calibration was able to reduce Brier score while preserving discriminatory performance.
  
e) Operational Considerations

At their selected classification thresholds:
- Gradient Boosting identified the largest number of subsequently readmitted patients.
- Calibrated Random Forest generated the lowest potential intervention workload.
- Logistic Regression offered an intermediate trade-off between potential intervention workload and discriminatory power.
The preferred model depends on hospital resource constraints, intervention effectiveness and the relative consequences of false positives and false negatives.

## 5. Final Model Selection

**Selected model: Logistic Regression (L1 Regularisation, C = 1, Class weighting = None, Classification Threshold = 0.10)**
- Although Gradient Boosting achieved better observed predictive performance, Logistic Regression was selected by prioritising inherent interpretability and model simplicity while accepting slightly lower observed predictive performance.
- This decision was guided by the principle of parsimony and represents a qualitative trade-off rather than a demonstrated statistical or clinical advantage.

## 6. Limitations
- Models tested had modest discriminatory performance and low precision, even when more complex models such as RF and GBC were explored. This could suggest that current features do not have sufficient predictive power (for instance, there is limited availability of detailed socioeconomic predictors which could affect 30 day readmission rates)
- Exclusion of subsequent patient encounters to ensure independence of observations
- Classification thresholds not optimised against actual clinical/operational costs and benefits.

## 7. Live Application
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://hospital-readmission-prediction-testing.streamlit.app/)

In my attempts to learn about deployment of ML tools, I created an interactive Streamlit application (with help from ChatGPT) to predict 30-day hospital readmission according to given user inputs on patient information.

The application features:
- Interactive patient information inputs.
- Automated feature engineering.
- Logistic Regression inference.
- Predicted readmission probabilities.
- Classification using an optimised threshold of 0.10.

**NOTE:** This application is an educational proof
of concept and is not a clinically validated tool.
Use fictional patient information only.
