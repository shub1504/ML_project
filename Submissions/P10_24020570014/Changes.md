
# CHANGES MADE IN THE REVISED ARTICLE

The revised manuscript has been updated to address the feedback received on the original ML Application Project article. The following changes were made to improve experimental validity, reproducibility, reporting, and interpretation.

## 1. Dataset Documentation and Data Quality

- Added the UCI Maternal Health Risk dataset to the project repository and documented its source and CC BY 4.0 licence.
- Clarified the discrepancy between the 1,013 instances reported in the UCI catalogue and the 1,014 records in the local dataset used for the experiments.
- Added a data-quality assessment covering missing values, duplicate records, repeated feature profiles, and conflicting labels.
- Investigated the two observations containing HeartRate = 7 through sensitivity analysis rather than automatically deleting them.

## 2. Validation Protocol and Baseline Comparisons

- Introduced majority-class and stratified DummyClassifier baselines using the grouped cross-validation protocol.
- Clarified the distinction between five-fold grouped model screening and nested grouped cross-validation.
- Used grouped splitting to reduce the risk of related or repeated feature profiles appearing across training and validation folds.
- Reported performance using mean and standard deviation across folds.

## 3. Model Evaluation and Reporting

- Expanded the comparison of five classifiers: Logistic Regression, Decision Tree, k-Nearest Neighbours, Support Vector Machine, and Multi-Layer Perceptron.
- Reported Macro-F1, balanced accuracy, and high-risk recall.
- Added a confusion matrix generated from actual out-of-fold predictions rather than manually reconstructed values.
- Expanded class-wise evaluation to highlight the comparatively weak recall for the medium-risk category.
- Distinguished screening results from nested cross-validation results to avoid mixing evaluation protocols.

## 4. Feature Analysis and Ablation

- Added feature-ablation experiments using the RBF Support Vector Machine.
- Evaluated the contribution of Age, SystolicBP, DiastolicBP, Blood Sugar, BodyTemp, and HeartRate by removing individual features and comparing performance.
- Included a blood-pressure-only configuration for comparison.
- Discussed feature importance as model-specific predictive contribution, not evidence of clinical causation.

## 5. HeartRate Sensitivity Analysis

- Investigated the effect of the two HeartRate = 7 observations on model performance.
- Compared model results with and without these observations.
- Retained the observations in the primary analysis and reported the sensitivity analysis separately.

## 6. Interpretation of Results

- Updated the manuscript tables, figures, and numerical results using the experiment outputs.
- Identified the RBF SVM as the strongest overall model in the nested grouped cross-validation comparison.
- Reported nested grouped-CV Macro-F1 of 0.6436 ± 0.0483, balanced accuracy of 0.6563 ± 0.0512, and high-risk recall of 0.7906 ± 0.0874.
- Explicitly acknowledged that the mean nested-CV high-risk recall was slightly below the predefined target of 0.80.
- Discussed the substantial confusion between medium-risk and low-risk predictions rather than relying on overall accuracy alone.

## 7. Application Context, Limitations, and Responsible Use

- Clarified the intended application context: an experimental decision-support prototype for antenatal assessment when all six input measurements are available.
- Emphasised that the application is not a diagnostic system and must not replace qualified healthcare professionals.
- Expanded the limitations concerning dataset size, duplicate and conflicting records, and the absence of independent external validation.
- Discussed the limitation of applying a dataset collected in rural Bangladesh to the context of rural antenatal care in India.

## 8. Reproducibility and Project Documentation

- Updated the project README and dependency documentation.
- Added experiment and preprocessing scripts, result tables, and visualisations.
- Updated the research notebook and checked sequential execution.
- Added automated tests for the project pipeline.
- Kept the source code, dataset, and experiment outputs in the separate project repository linked in metadata.yml.

## 9. AI Use Statement

- Included an AI-use declaration in the revised manuscript describing the assistance used during research development, coding, documentation, and manuscript preparation.
- The experimental methodology, evaluation outputs, interpretation, and final responsibility for the submitted work remain with the author.
