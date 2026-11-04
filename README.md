# GesturAI Machine Learning Suite 🚀

![GesturAI Hero](data/outputs/hero.png)

GesturAI is an industrial gesture recognition system designed for high-throughput sensor data analysis. It leverages a rigorous **Classical Machine Learning and Statistical Pattern Recognition** pipeline—combining Time/Frequency Feature Engineering, Ensemble Learning (Random Forest + Gradient Boosting), and transparent explainability to achieve state-of-the-art accuracy in human activity recognition (HAR).

### 🌐 Live Demo
- **Streamlit Dashboard**: [ai-grp-est-2.onrender.com](https://ai-grp-est-2.onrender.com/)

---

## 🧠 Machine Learning & Pattern Recognition Architecture

GesturAI aligns directly with the core disciplines of machine learning and statistical pattern recognition:

### 1. Data Pre-Processing & Feature Engineering (Data Reduction)
Extracts 159 time-domain and frequency-domain statistical moments from 200-sample sliding windows (2 seconds at 100 Hz):
- **Central Tendency & Dispersion**: Mean, Median, Variance, Standard Deviation, Range (Peak-to-Peak), Interquartile Range (IQR), Mean Absolute Deviation (MAD).
- **Extremes & Kinematics**: Min, Max, 10th & 90th Percentiles, Root Mean Square (RMS).
- **Dynamics & Jerk**: First-order differential standard deviation ($\Delta\text{acc}$, $\Delta\text{gyro}$).
- **Frequency Domain**: Fast Fourier Transform (FFT) spectral energy, peak dominant frequency, spectral mean.
- **Cross-Axis Correlations**: Spatial sensor synergy (Acc X-Y, X-Z, Y-Z, Gyro X-Y, X-Z, Y-Z, AccRes-GyroRes).

### 2. Physics Layer (Rotation Invariance)
Combines orthogonal sensor axes into resultant magnitudes:
$$a_{res} = \sqrt{a_x^2 + a_y^2 + a_z^2}, \quad g_{res} = \sqrt{g_x^2 + g_y^2 + g_z^2}$$
Ensures activity classification is robust regardless of watch/phone orientation.

### 3. Classification Benchmark & Ensemble Learning
Trained and evaluated across standard classification algorithms:
- **Logistic Regression**: Multinomial linear decision boundaries.
- **Naïve Bayes (GaussianNB)**: Conditional probability feature modeling.
- **K-Nearest Neighbours (K-NN)**: Non-parametric distance-weighted voting.
- **Support Vector Machine (Linear SVM)**: Maximum-margin hyperplane classification.
- **Tree-Based Methods**: Decision Tree baseline.
- **Bagging (Random Forests)**: Ensemble of decorrelated deep trees.
- **Boosting (HistGradientBoosting / XGBoost class & AdaBoost)**: Gradient-boosted additive decision trees.
- **Production Ensemble**: Weighted soft-voting ensemble of Random Forest and HistGradientBoosting achieving **73.0% accuracy** and **98.4% macro specificity** on unseen test subjects across 18 classes.

### 4. Regression & Regularization Module
Models continuous resultant kinetic acceleration from tri-axial sensor inputs:
- Linear Regression, Multiple Linear Regression, Polynomial Regression (Degree 2)
- Ridge Regularization (L2) and Lasso Regularization (L1)
- Evaluated via RMSE, MAE, Pearson Correlation, and $R^2$.

### 5. Unsupervised Clustering & Association Rules
- **Hierarchical Clustering**: Agglomerative clustering (Ward Linkage) discovers activity archetypes (dynamic vs. fine motor).
- **Density-Based Clustering (DBSCAN)**: Isolates core gesture clusters and movement noise.
- **Association Rule Learning (Apriori Algorithm)**: Mines frequent sequential transitions between activities (Support, Confidence, Lift).

---

## 📊 Dataset Information

GesturAI is trained on the **WISDM v2.0 Dataset**.

📥 **Raw Dataset**: [WISDM Smartphone and Smartwatch Activity and Biometrics Dataset – UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset)

📦 **Processed CSV**: [processed_full_dataset.csv – Google Drive](https://drive.google.com/file/d/1IUKuPwNSmLtwD1q21ZSC0GmHhAsrX0a7/view?usp=sharing)

| Metric | Value |
| :--- | :--- |
| **Total Records** | 3,440,324 |
| **Subjects** | 51 (Subject-Independent Split) |
| **Activities** | 18 |
| **Inference Frames** | 34,326 |
| **Sensor Axes** | 8 (Acc XYZ + Res, Gyro XYZ + Res) |
| **Test Accuracy** | 73.0% (Unseen Test Subjects) |
| **Macro Specificity** | 98.4% |

**18 Activities**: Walking, Jogging, Stairs, Sitting, Standing, Typing, Brushing Teeth, Eating Soup, Eating Chips, Eating Pasta, Drinking, Eating Sandwich, Kicking, Playing Catch, Dribbling, Writing, Clapping, Folding Clothes.

---

## 📁 Project Structure

```text
gestureai/
├── data/
│   ├── raw/                    # Original WISDM dataset
│   ├── processed/              # Preprocessed CSVs, feature caches, encoders
│   ├── outputs/                # Benchmark tables, Confusion Matrix, Feature Importance
│   └── results/                # Precomputed subject-specific Parquet inference files
├── models/                     # Saved best ML model (best_model.joblib)
├── reports/                    # Industrial evaluation and design reports
├── src/                        # Core source code
│   ├── model.py                # ML models, feature extraction, ensemble definition
│   ├── main.py                 # Full ML training & evaluation pipeline
│   ├── api.py                  # High-throughput Flask sensor API
│   ├── dashboard.py            # Streamlit 6-Tab Industrial Master Suite
│   ├── controller.py           # Central orchestrator for the environment
│   ├── precompute_results.py   # Batch ML inference and XAI Parquet exporter
│   ├── export_csv.py           # Data merging and export utility
│   ├── generate_missing_plots.py # Visual asset generation
│   └── check_rows.py           # Data row validation utility
├── requirements.txt            # Project dependencies
└── README.md                   # This file
```

---

## ⚡ Quick Start

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Using the Controller
| Command | Description |
| :--- | :--- |
| `python src/controller.py train` | Run the complete ML training pipeline and precompute inference |
| `python src/controller.py dev` | Start the Flask streaming API and Streamlit dashboard |
| `python src/controller.py all` | Clean cache, retrain models, and deploy the application |
