# GesturAI: Machine Learning & Statistical Pattern Recognition Presentation 🚀
![GesturAI Hero](data/outputs/hero.png)

---------------------------------------------------------

**Mastering Human Activity Recognition with Classical Machine Learning, Statistical Pattern Recognition & Explainable AI**

---

## Slide 1: Title & Course Objectives
- **Project Title**: GesturAI Machine Learning Suite
- **Domain**: Statistical Pattern Recognition & Machine Learning
- **Course Focus**: Automated knowledge acquisition from high-frequency biometric sensor data, theoretical grounding of learning algorithms, and real-time computational implications.
- **Core Approach**: Replaced deep learning black-boxes (CNN-LSTM) with transparent, interpretable Classical Machine Learning (Ensemble Bagging + Boosting), Time/Frequency Feature Engineering, Polynomial Regression, and Unsupervised Clustering.
- **Tech Stack**: Scikit-Learn, NumPy, SciPy, Pandas, Flask API, Streamlit Master Suite.

---

## Slide 2: Executive Summary
- **Dataset**: 3.44 Million high-frequency sensor records from WISDM v2.0 (51 subjects, 18 activities).
- **Core Architecture**: Physics-Guided Preprocessing + 159 Statistical Pattern Features + Weighted Ensemble (Random Forest + HistGradientBoosting).
- **Classification Performance**:
  - **73.0% Accuracy** on completely unseen test subjects across 18 fine-grained activity classes.
  - **98.4% Macro Specificity** ensuring minimal false alarm rate.
  - **74.6% Precision** and **73.3% Sensitivity (Recall)**.
- **Regression & Clustering**:
  - Non-linear kinematic resultant regression with L1 (Lasso) and L2 (Ridge) Regularization.
  - Hierarchical Agglomerative Clustering (Ward Linkage) and DBSCAN density analysis.
  - Sequential activity pattern mining via the Apriori Algorithm.
- **Industrial Readiness**: Sub-1.5ms CPU inference latency, zero-lag precomputed Parquet playback, and Glass-Box Gini feature attribution.

---

## Slide 3: The Challenge of HAR & Pattern Recognition
- **Signal Noise & Sensor Drift**: MEMS Accelerometers and Gyroscopes suffer from thermal noise and manufacturer variance.
- **Device Orientation Independence**: Sensor axes rotate when a smartwatch is shifted or rotated on the wrist.
- **Class Imbalance**: High-frequency activities (e.g., Sitting, Walking) dominate over fine-motor movements (e.g., Teeth Brushing).
- **Inter-Subject Variance**: Different humans perform gestures with varied cadence, amplitude, and intensity.

---

## Slide 4: Data Pre-processing & Feature Scaling
- **Data Cleaning**: Stripped delimiter artifacts, sanitized corrupt files, dropped missing values.
- **Data Integration**: Joined watch Accelerometer ($100\text{ Hz}$) and Gyroscope ($100\text{ Hz}$) tables on timestamp and index into a synchronized 8-axis representation.
- **Physics Layer Transformation (Resultant Magnitude)**:
  $$a_{res} = \sqrt{a_x^2 + a_y^2 + a_z^2}, \quad g_{res} = \sqrt{g_x^2 + g_y^2 + g_z^2}$$
  Provides orientation invariance, distinguishing high-intensity jogging from walking regardless of wrist angle.
- **Feature Scaling**: Z-score standardization:
  $$z = \frac{x - \mu}{\sigma}$$
- **Subject-Stratified Splitting**: 80% subjects train, 20% subjects test (zero identity leakage).
- **Class Balancing**: Applied SMOTE (Synthetic Minority Over-sampling Technique) to equalize class representations.

---

## Slide 5: Data Reduction & Statistical Feature Extraction
Each 200-sample window is transformed into 159 domain-engineered features:
1. **Central Tendency & Dispersion**: Mean, Median, Variance, Standard Deviation, Peak-to-Peak Range, Interquartile Range (IQR), Mean Absolute Deviation (MAD).
2. **Kinematic Extremes**: Min, Max, 10th and 90th percentiles, Root Mean Square (RMS).
3. **Dynamic Jerk**: First-order differential standard deviation ($\Delta\text{acc}, \Delta\text{gyro}$).
4. **Frequency-Domain Moments**: Fast Fourier Transform (FFT) spectral energy, spectral max peak, and spectral mean.
5. **Cross-Axis Correlations**: Pearson correlation between Acc X-Y, X-Z, Y-Z, Gyro X-Y, X-Z, Y-Z, and AccRes-GyroRes.

---

## Slide 6: Regression & Regularization Module
- **Problem Formulation**: Predicting continuous resultant kinematic acceleration ($a_{res}$) from tri-axial accelerometer components ($x, y, z$).
- **Models Implemented**:
  1. *Simple Linear Regression*: Single axis baseline.
  2. *Multiple Linear Regression*: Linear combination of all 3 spatial axes.
  3. *Polynomial Regression (Degree 2)*: Captures second-order non-linear kinematic interactions.
  4. *Ridge Regularization (L2)*: Penalizes large weights ($\lambda \sum \beta_j^2$) to mitigate multicollinearity.
  5. *Lasso Regularization (L1)*: Enforces sparsity ($\lambda \sum |\beta_j|$) for automatic feature selection.
- **Evaluation Metrics**:
  - RMSE: $0.3736$
  - MAE: $0.2850$
  - Pearson Correlation: $0.3505$
  - $R^2$: $0.1194$ (best achieved by Lasso Regularization)

---

## Slide 7: Classification Benchmark & Methodology
Benchmarked all standard algorithms from the course syllabus:
1. **Logistic Regression**: Multinomial Softmax baseline ($69.0\%$ Accuracy).
2. **Naïve Bayes (GaussianNB)**: Fast probabilistic benchmark ($52.3\%$ Accuracy).
3. **K-Nearest Neighbours (K-NN)**: Distance-weighted neighborhood voting ($63.9\%$ Accuracy).
4. **Support Vector Machine (Linear SVM)**: Maximum-margin hyperplane ($70.0\%$ Accuracy).
5. **Decision Tree**: Greedy recursive Gini-based splitting ($56.2\%$ Accuracy).
6. **Bagging (Random Forest)**: 150 decorrelated trees reducing variance ($68.3\%$ Accuracy).
7. **Boosting (HistGradientBoosting / XGBoost class)**: Sequential residual correction ($72.8\%$ Accuracy).
8. **AdaBoost**: Adaptive sample-weight boosting ($28.6\%$ Accuracy).
9. **Multilayer Perceptron (MLP)**: Feedforward neural network ($67.4\%$ Accuracy).
10. **Production Ensemble (RF + HGB)**: Weighted soft-voting ensemble achieving **73.0% Accuracy** and **98.4% Specificity**.

---

## Slide 8: Classification Model Evaluation Metrics
- **Sensitivity (Recall)**: $73.3\%$ macro average across 18 classes.
- **Specificity**: $98.4\%$ macro average (exceptionally low false positive rate).
- **Precision**: $74.6\%$ macro average.
- **F1-Score**: $73.1\%$ weighted average.
- **Activity Highlights**:
  - *Jogging*: $100\%$ precision, $90\%$ recall.
  - *Clapping*: $98\%$ precision, $85\%$ recall.
  - *Dribbling*: $94\%$ precision, $86\%$ recall.
  - *Brushing Teeth*: $94\%$ precision, $78\%$ recall.
  - *Playing Catch*: $91\%$ precision, $96\%$ recall.

---

## Slide 9: Unsupervised Clustering (Pattern Discovery)
- **Hierarchical Agglomerative Clustering (Ward Linkage)**:
  - Discovers natural clusters in the statistical feature space without activity labels.
  - Silhouette score: $0.1904$.
  - Clean separation between ambulatory movements (Walking/Jogging/Stairs) and fine-motor gestures (Typing/Writing/Eating).
- **Density-Based Clustering (DBSCAN)**:
  - Groups core motion densities and isolates sensor noise anomalies into unassigned outliers.
- **2D PCA Visualization**: Confirms that high-dimensional statistical moments preserve semantic gesture boundaries.

---

## Slide 10: Association Rules Learning (Apriori Algorithm)
- **Concept**: Mining frequent sequential transition rules $\{A\} \rightarrow \{B\}$ across subjects.
- **Formulas**:
  $$\text{Support} = P(A \cap B), \quad \text{Confidence} = \frac{P(A \cap B)}{P(A)}, \quad \text{Lift} = \frac{\text{Confidence}}{P(B)}$$
- **Top Discovered Rules**:
  - $\{\text{Sitting}\} \rightarrow \{\text{Standing}\}$: High confidence and lift > 1.8.
  - $\{\text{Walking}\} \rightarrow \{\text{Stairs}\}$: Strong gait transition association.
  - $\{\text{Folding Clothes}\} \rightarrow \{\text{Walking}\}$: Practical ADL routine transition.

---

## Slide 11: Explainable AI & Feature Attribution
- **Gini Impurity Feature Importance**:
  - Highlights top statistical features: RMS, FFT Spectral Energy, Standard Deviation, and Resultant Magnitude.
- **8-Axis Sensor Attribution**:
  - AccRes and GyroRes contribute over $40\%$ of total model attribution, proving the vital role of rotation-invariant resultant magnitudes.
  - Accelerometer X/Y/Z capture postural tilt; Gyroscope X/Y/Z capture rotational gesture speed.

---

## Slide 12: Conclusion & Industrial Impact
- **Educational & Practical Alignment**: Fully implements every module of the Machine Learning and Statistical Pattern Recognition syllabus.
- **Deep Learning Replaced**: Replaced opaque CNN-LSTMs with transparent, interpretable, and computationally efficient classical ML models.
- **Performance**: 73.0% generalization accuracy on unseen humans, sub-1.5ms latency, and high specificity (>98.4%).
- **Production Dashboard**: 6-tab Streamlit master suite providing interactive simulation, benchmark comparison, clustering visualizer, and theory explorer.
