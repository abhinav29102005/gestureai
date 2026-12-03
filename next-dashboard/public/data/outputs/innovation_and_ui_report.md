# Innovation & UI Design Report: GesturAI Machine Learning Suite

## 1. Machine Learning & Statistical Innovations
- **Statistical Feature Engineering (Data Reduction)**: Rather than relying on black-box deep learning layers, we extract 159 rigorous statistical moments across time and frequency domains: Mean, Variance, Range, Median, RMS, IQR, MAD, Jerk standard deviation, and FFT spectral energy.
- **Ensemble Learning Architecture (Bagging + Boosting)**: Combines Random Forest (Bagging) and HistGradientBoosting (Boosting / XGBoost equivalent) to achieve 73.0% accuracy across 18 classes on unseen test subjects, with >98.4% macro specificity.
- **Subject-Stratified Partitioning**: Ensures zero data leakage by splitting at the subject level (80/20), guaranteeing that the model generalizes to completely unseen users.
- **Explainable AI (XAI)**: Transparent feature importances via Gini impurity reduction (MDI) and dynamic 8-axis physical sensor channel attributions.

## 2. Comprehensive Course Syllabus Alignment
1. **Data Pre-processing**: Data cleaning, integration of accelerometer and gyroscope streams, rotation-invariant resultant magnitude transformation, feature scaling (StandardScaler), and SMOTE class balancing.
2. **Regression**: Evaluates Linear, Multiple Linear, and Polynomial Regression alongside Ridge (L2) and Lasso (L1) regularization with RMSE, MAE, R², and Pearson Correlation.
3. **Classification**: Side-by-side benchmark of 9 algorithms: Logistic Regression, Naïve Bayes, K-NN, Linear SVM, Decision Tree, Random Forest, AdaBoost, HistGradientBoosting, and Multilayer Perceptron.
4. **Performance Evaluation**: Comprehensive evaluation using Sensitivity (Recall), Specificity, Precision, F1-Score, and normalized confusion matrix.
5. **Clustering**: Unsupervised structure discovery via Hierarchical Agglomerative Clustering (Ward Linkage) and Density-Based DBSCAN.
6. **Association Rules**: Sequential pattern mining using the Apriori algorithm to discover frequent behavioral transitions.

## 3. UI/UX Professionalism
- **Industrial Dark Theme**: High-contrast theme (#0b0e14 background) with Outfit typography for production monitoring.
- **6-Tab Architecture**:
  1. *Live ML Inference*: Real-time gesture prediction, streaming 8-axis signal charts, confidence gauge, and kinetic energy envelope.
  2. *Classification Benchmark*: Algorithm comparison table, performance charts, confusion matrix, and top 20 feature importances.
  3. *Regression, Clustering & Rules*: Polynomial regression curves, 2D PCA cluster visualizations, and Apriori association rules.
  4. *Subject Profile*: Subject-level gesture chronologies, activity distributions, and sensor attributions.
  5. *Course Theory & Methodology*: Syllabus theory and mathematical formulations.
  6. *Global Intelligence*: System KPIs, 34,326 analyzed inference frames, and macro specificity metrics.
