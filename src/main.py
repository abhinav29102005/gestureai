"""
GesturAI Industrial Suite - Machine Learning & Statistical Pattern Recognition Pipeline
Aligned with Course Syllabus:
- Data Pre-processing: Cleaning, Integration, Transformation, Reduction, Scaling, Train-Test Split
- Regression: Linear, Multiple Linear, Polynomial, Regularization (Ridge, Lasso), RMSE, MAE, R2, Correlation
- Classification: Logistic Regression, Naive Bayes, KNN, SVM, Decision Trees, Bagging (RF), Boosting (AdaBoost, HistGradientBoosting)
- Evaluation: Accuracy, Sensitivity (Recall), Specificity, Precision, F1-Score, Confusion Matrix
- Clustering: Hierarchical (Agglomerative), Density-Based (DBSCAN), K-Means
- Association Rules Learning: Apriori Frequent Itemset & Activity Sequence Mining
"""

import os
import sys
import glob
import json
import logging
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler, PolynomialFeatures
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    silhouette_score,
)
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTE

from model import extract_window_features, GestureMLClassifier, SENSOR_CHANNELS, get_ml_model_catalog

# --- INDUSTRIAL LOGGING ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- CONFIGURATION ---
DATASET_ROOT = "data/raw/wisdm-dataset"
RAW_DIR = os.path.join(DATASET_ROOT, "raw", "watch")
CACHE_FILE = "data/processed/data_cache.joblib"
ML_FEAT_CACHE = "data/processed/ml_features_cache.joblib"
OUTPUT_DIR = "data/outputs"
WINDOW_SIZE = 200
STRIDE = 100


# ==============================================================================
# MODULE 1: DATA PRE-PROCESSING & FEATURE ENGINEERING
# ==============================================================================
def load_and_preprocess(force_reload=False):
    """
    1. Data Cleaning: Filter corrupted rows, strip delimiters, remove missing values.
    2. Data Integration: Merge Accelerometer and Gyroscope streams by timestamp & index.
    3. Data Transformation: Calculate Resultant Magnitude (Physics Layer) for rotation invariance.
    4. Splitting: Split 80/20 by subject ID to avoid identity leakage.
    5. Feature Scaling: Apply StandardScaler normalization.
    6. Windowing & Resampling: Extract 200-sample temporal windows, balance via SMOTE.
    """
    if not force_reload and os.path.exists(CACHE_FILE):
        logger.info("Loading preprocessed window dataset from cache...")
        return joblib.load(CACHE_FILE)

    logger.info("Starting industrial-scale data loading and integration (Watch)...")
    def read_sensor_type(sensor_type):
        path = os.path.join(DATASET_ROOT, "raw", "watch", sensor_type)
        all_files = glob.glob(os.path.join(path, "*.txt"))
        dfs = []
        for f in all_files:
            try:
                temp = pd.read_csv(
                    f, header=None, names=['user_id', 'activity', 'timestamp', 'x', 'y', 'z'],
                    engine='c', on_bad_lines='skip'
                )
                temp['z'] = temp['z'].astype(str).str.replace(';', '').astype(float)
                temp['res'] = np.sqrt(temp['x']**2 + temp['y']**2 + temp['z']**2)
                dfs.append(temp)
            except Exception as e:
                logger.warning(f"Skipping corrupt file {f}: {e}")
        return pd.concat(dfs, ignore_index=True)

    acc_df = read_sensor_type("accel")
    gyro_df = read_sensor_type("gyro")

    acc_df = acc_df.sort_values(['user_id', 'activity', 'timestamp'])
    gyro_df = gyro_df.sort_values(['user_id', 'activity', 'timestamp'])
    acc_df['idx'] = acc_df.groupby(['user_id', 'activity']).cumcount()
    gyro_df['idx'] = gyro_df.groupby(['user_id', 'activity']).cumcount()

    merged = pd.merge(acc_df, gyro_df, on=['user_id', 'activity', 'idx'], suffixes=('_acc', '_gyro'))

    activity_map = {
        'A': 'Walking', 'B': 'Jogging', 'C': 'Stairs', 'D': 'Sitting', 'E': 'Standing',
        'F': 'Typing', 'G': 'Brushing Teeth', 'H': 'Eating Soup', 'I': 'Eating Chips', 'J': 'Eating Pasta',
        'K': 'Drinking', 'L': 'Eating Sandwich', 'M': 'Kicking', 'O': 'Playing Catch', 'P': 'Dribbling',
        'Q': 'Writing', 'R': 'Clapping', 'S': 'Folding Clothes'
    }
    merged['activity_name'] = merged['activity'].map(activity_map)
    le = LabelEncoder()
    merged['activity_idx'] = le.fit_transform(merged['activity_name'])

    sensors = SENSOR_CHANNELS
    subjects = merged['user_id'].unique()
    np.random.seed(42)
    np.random.shuffle(subjects)
    train_subs = subjects[:int(0.8 * len(subjects))]
    test_subs = subjects[int(0.8 * len(subjects)):]

    train_df = merged[merged['user_id'].isin(train_subs)].copy()
    test_df = merged[merged['user_id'].isin(test_subs)].copy()

    scaler = StandardScaler()
    train_df[sensors] = scaler.fit_transform(train_df[sensors])
    test_df[sensors] = scaler.transform(test_df[sensors])

    def get_windows(data):
        X, y = [], []
        for _, g in data.groupby(['user_id', 'activity_name']):
            f = g[sensors].values
            l = g['activity_idx'].values
            for i in range(0, len(f) - WINDOW_SIZE, STRIDE):
                X.append(f[i:i + WINDOW_SIZE])
                y.append(np.bincount(l[i:i + WINDOW_SIZE]).argmax())
        return np.array(X), np.array(y)

    X_tr, y_tr = get_windows(train_df)
    X_te, y_te = get_windows(test_df)

    # Class balancing with SMOTE on flattened windows
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_tr.reshape(len(X_tr), -1), y_tr)
    X_tr = X_res.reshape(-1, WINDOW_SIZE, 8)
    y_tr = y_res

    result = (X_tr, y_tr, X_te, y_te, le, scaler, sensors)
    joblib.dump(result, CACHE_FILE)
    return result


def extract_or_load_ml_features(X_tr, y_tr, X_te, y_te):
    """
    Data Reduction & Feature Extraction:
    Extracts statistical pattern recognition features (mean, std, max, min, RMS, IQR, FFT energy, etc.)
    """
    if os.path.exists(ML_FEAT_CACHE):
        logger.info("Loading extracted ML statistical features from cache...")
        return joblib.load(ML_FEAT_CACHE)

    logger.info("Extracting time & frequency domain statistical features (Data Reduction)...")
    t0 = time.time()
    f_tr, feat_names = extract_window_features(X_tr, return_feature_names=True)
    f_te = extract_window_features(X_te, return_feature_names=False)
    logger.info(f"Extracted {f_tr.shape[1]} features in {time.time()-t0:.2f}s. Train shape: {f_tr.shape}")

    feat_scaler = StandardScaler()
    f_tr_scaled = feat_scaler.fit_transform(f_tr)
    f_te_scaled = feat_scaler.transform(f_te)

    res = (f_tr_scaled, y_tr, f_te_scaled, y_te, feat_names, feat_scaler)
    joblib.dump(res, ML_FEAT_CACHE)
    return res


# ==============================================================================
# MODULE 2: REGRESSION (Linear, Multiple, Polynomial & Regularization)
# ==============================================================================
def run_regression_module(X_tr, X_te):
    """
    Implements Course Objectives for Regression:
    - Linear Regression
    - Multiple Linear Regression
    - Polynomial Regression (Degree 2)
    - Regularization: Ridge (L2) and Lasso (L1)
    - Evaluation: RMSE, MAE, Pearson Correlation, R-Squared
    
    Target: Predict physical kinetic resultant acceleration (res_acc) from tri-axial components (x, y, z).
    """
    logger.info("Running Regression Module (Linear, Polynomial, Ridge, Lasso)...")
    # Sample 10,000 observations to keep execution fast and representative
    np.random.seed(42)
    sample_idx_tr = np.random.choice(len(X_tr), size=min(10000, len(X_tr)), replace=False)
    sample_idx_te = np.random.choice(len(X_te), size=min(3000, len(X_te)), replace=False)

    # Sensors: 0:x_acc, 1:y_acc, 2:z_acc, 3:res_acc
    X_train_reg = X_tr[sample_idx_tr, :, 0:3].mean(axis=1) # (N, 3) Multiple inputs
    y_train_reg = X_tr[sample_idx_tr, :, 3].mean(axis=1)   # (N,) Target resultant magnitude

    X_test_reg = X_te[sample_idx_te, :, 0:3].mean(axis=1)
    y_test_reg = X_te[sample_idx_te, :, 3].mean(axis=1)

    # 1. Simple Linear Regression (Single axis: x_acc -> res_acc)
    slr = LinearRegression()
    slr.fit(X_train_reg[:, [0]], y_train_reg)
    y_pred_slr = slr.predict(X_test_reg[:, [0]])

    # 2. Multiple Linear Regression (x_acc, y_acc, z_acc -> res_acc)
    mlr = LinearRegression()
    mlr.fit(X_train_reg, y_train_reg)
    y_pred_mlr = mlr.predict(X_test_reg)

    # 3. Polynomial Regression (Degree 2)
    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_train_poly = poly.fit_transform(X_train_reg)
    X_test_poly = poly.transform(X_test_reg)

    plr = LinearRegression()
    plr.fit(X_train_poly, y_train_reg)
    y_pred_plr = plr.predict(X_test_poly)

    # 4. Regularization: Ridge Regression (L2 Penalty)
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train_poly, y_train_reg)
    y_pred_ridge = ridge.predict(X_test_poly)

    # 5. Regularization: Lasso Regression (L1 Penalty)
    lasso = Lasso(alpha=0.01)
    lasso.fit(X_train_poly, y_train_reg)
    y_pred_lasso = lasso.predict(X_test_poly)

    def eval_reg(y_true, y_pred):
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae = float(mean_absolute_error(y_true, y_pred))
        r2 = float(r2_score(y_true, y_pred))
        corr = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 0 else 0.0
        return {"RMSE": round(rmse, 4), "MAE": round(mae, 4), "R2": round(r2, 4), "Correlation": round(corr, 4)}

    reg_results = {
        "Simple Linear Regression": eval_reg(y_test_reg, y_pred_slr),
        "Multiple Linear Regression": eval_reg(y_test_reg, y_pred_mlr),
        "Polynomial Regression (Deg 2)": eval_reg(y_test_reg, y_pred_plr),
        "Ridge Regularization (L2)": eval_reg(y_test_reg, y_pred_ridge),
        "Lasso Regularization (L1)": eval_reg(y_test_reg, y_pred_lasso),
    }

    # Save metrics JSON
    with open(os.path.join(OUTPUT_DIR, "regression_metrics.json"), "w") as f:
        json.dump(reg_results, f, indent=2)

    # Plot Regression Performance
    plt.figure(figsize=(10, 5))
    plt.style.use('dark_background')
    plt.scatter(y_test_reg[:200], y_pred_plr[:200], alpha=0.6, color="#00f2fe", label="Polynomial Reg (Deg 2)")
    plt.scatter(y_test_reg[:200], y_pred_mlr[:200], alpha=0.6, color="#7ee787", label="Multiple Linear Reg")
    plt.plot([y_test_reg[:200].min(), y_test_reg[:200].max()], [y_test_reg[:200].min(), y_test_reg[:200].max()], 'r--', label='Ideal Fit')
    plt.title("Kinetic Resultant Regression (True vs Predicted)")
    plt.xlabel("True Kinematic Intensity")
    plt.ylabel("Predicted Intensity")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "regression_evaluation.png"), transparent=True)
    plt.close()

    logger.info("Regression Evaluation Complete:")
    for m_name, m_scores in reg_results.items():
        logger.info(f"  {m_name:30s} -> R2: {m_scores['R2']:.4f} | RMSE: {m_scores['RMSE']:.4f} | Corr: {m_scores['Correlation']:.4f}")
    return reg_results


# ==============================================================================
# MODULE 3: CLASSIFICATION BENCHMARK & EVALUATION
# ==============================================================================
def compute_sensitivity_specificity(y_true, y_pred, num_classes):
    """
    Computes per-class and macro-averaged Sensitivity (Recall) and Specificity.
    Sensitivity = TP / (TP + FN)
    Specificity = TN / (TN + FP)
    """
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))
    total_samples = np.sum(cm)
    sensitivities = []
    specificities = []

    for i in range(num_classes):
        tp = cm[i, i]
        fn = np.sum(cm[i, :]) - tp
        fp = np.sum(cm[:, i]) - tp
        tn = total_samples - (tp + fn + fp)

        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        sensitivities.append(sens)
        specificities.append(spec)

    return float(np.mean(sensitivities)), float(np.mean(specificities)), sensitivities, specificities


def run_classification_benchmark(f_tr, y_tr, f_te, y_te, le):
    """
    Benchmarks all Classification algorithms specified in the course syllabus:
    - Logistic Regression
    - Naïve Bayes
    - K-Nearest Neighbours (K-NN)
    - Support Vector Machine (Linear SVM)
    - Tree-based Methods (Decision Tree)
    - Bagging: Random Forest
    - Boosting: AdaBoost
    - Boosting: HistGradientBoosting (XGBoost equivalent)
    - Multilayer Perceptron (ANN)
    
    Evaluates:
    - Accuracy, Sensitivity (Recall), Specificity, Precision, F1-Score (macro & weighted)
    """
    logger.info("Running Course-Aligned Classification Benchmark...")
    models = get_ml_model_catalog(random_state=42)
    benchmark_results = {}
    num_classes = len(le.classes_)

    for name, clf in models.items():
        logger.info(f"Training {name}...")
        t0 = time.time()
        clf.fit(f_tr, y_tr)
        train_time = time.time() - t0

        y_pred = clf.predict(f_te)

        acc = float(accuracy_score(y_te, y_pred))
        macro_prec = float(precision_score(y_te, y_pred, average='macro', zero_division=0))
        macro_rec = float(recall_score(y_te, y_pred, average='macro', zero_division=0))
        weighted_f1 = float(f1_score(y_te, y_pred, average='weighted', zero_division=0))
        macro_f1 = float(f1_score(y_te, y_pred, average='macro', zero_division=0))

        macro_sens, macro_spec, _, _ = compute_sensitivity_specificity(y_te, y_pred, num_classes)

        benchmark_results[name] = {
            "Accuracy": round(acc, 4),
            "Sensitivity": round(macro_sens, 4),
            "Specificity": round(macro_spec, 4),
            "Precision": round(macro_prec, 4),
            "Recall": round(macro_rec, 4),
            "F1_Weighted": round(weighted_f1, 4),
            "F1_Macro": round(macro_f1, 4),
            "Train_Time_Sec": round(train_time, 2)
        }
        logger.info(
            f"  {name:22s} | Acc: {acc:.4f} | Sens: {macro_sens:.4f} | Spec: {macro_spec:.4f} | Prec: {macro_prec:.4f} | F1: {weighted_f1:.4f}"
        )

    # Save benchmark table JSON
    with open(os.path.join(OUTPUT_DIR, "ml_benchmark_metrics.json"), "w") as f:
        json.dump(benchmark_results, f, indent=2)

    # Plot Model Comparison Bar Chart
    plt.figure(figsize=(12, 6))
    plt.style.use('dark_background')
    df_bm = pd.DataFrame(benchmark_results).T
    x_pos = np.arange(len(df_bm))
    width = 0.25

    plt.bar(x_pos - width, df_bm['Accuracy'], width, label='Accuracy', color='#00f2fe')
    plt.bar(x_pos, df_bm['Sensitivity'], width, label='Sensitivity (Recall)', color='#7ee787')
    plt.bar(x_pos + width, df_bm['Specificity'], width, label='Specificity', color='#a78bfa')

    plt.xticks(x_pos, df_bm.index, rotation=35, ha='right')
    plt.ylabel('Score (0.0 - 1.0)')
    plt.title('Course Classification Benchmark: Performance Across ML Algorithms')
    plt.legend()
    plt.ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "model_comparison.png"), transparent=True)
    plt.close()

    return benchmark_results


def train_production_ensemble(f_tr, y_tr, f_te, y_te, le, feat_names):
    """
    Trains the production GestureMLClassifier (Random Forest + HistGradientBoosting ensemble)
    and saves the model and evaluation artifacts.
    """
    logger.info("Training Production Ensemble (GestureMLClassifier: RF + HistGradientBoosting)...")
    clf = GestureMLClassifier(n_estimators=150, max_depth=22, random_state=42)
    clf.fit(f_tr, y_tr, is_extracted=True)
    clf.feature_names_ = feat_names

    y_pred = clf.predict(f_te, is_extracted=True)
    acc = accuracy_score(y_te, y_pred)
    f1 = f1_score(y_te, y_pred, average='weighted')
    macro_sens, macro_spec, _, _ = compute_sensitivity_specificity(y_te, y_pred, len(le.classes_))

    logger.info(f"🔥 Production ML Ensemble Result: Accuracy: {acc:.4f} | Sensitivity: {macro_sens:.4f} | Specificity: {macro_spec:.4f} | F1: {f1:.4f}")
    
    report = classification_report(y_te, y_pred, target_names=le.classes_, zero_division=0)
    logger.info("\n" + report)

    # Save model
    clf.save("models/best_model.joblib")
    logger.info("Saved production model to models/best_model.joblib")

    # Plot Confusion Matrix
    cm = confusion_matrix(y_te, y_pred)
    cm_norm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-8)

    plt.figure(figsize=(14, 12))
    plt.style.use('dark_background')
    sns.heatmap(
        cm_norm, annot=True, fmt='.2f', cmap='Blues',
        xticklabels=le.classes_, yticklabels=le.classes_
    )
    plt.title('GesturAI Machine Learning Confusion Matrix (Ensemble)')
    plt.xlabel('Predicted Gesture')
    plt.ylabel('True Gesture')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), transparent=True)
    plt.close()

    # Plot Top 20 Feature Importances
    if clf.feature_importances_ is not None:
        plt.figure(figsize=(10, 6))
        plt.style.use('dark_background')
        importances = clf.feature_importances_
        indices = np.argsort(importances)[-20:]
        top_names = [feat_names[i] for i in indices]
        top_scores = importances[indices]

        plt.barh(range(len(indices)), top_scores, color='#00f2fe', align='center')
        plt.yticks(range(len(indices)), top_names)
        plt.xlabel('Gini Feature Importance (MDI)')
        plt.title('Top 20 Statistical Pattern Recognition Features')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), transparent=True)
        plt.close()

    return clf


# ==============================================================================
# MODULE 4: CLUSTERING (Hierarchical & Density-based)
# ==============================================================================
def run_clustering_module(f_te, y_te, le):
    """
    Implements Course Objectives for Clustering:
    - Hierarchical Methods: Agglomerative Clustering (Ward Linkage)
    - Density-Based Methods: DBSCAN
    - K-Means Clustering for centroid discovery
    Evaluates pattern structure in unsupervised feature space.
    """
    logger.info("Running Unsupervised Clustering Module (Hierarchical & DBSCAN)...")
    # Sample 1500 points for clear visualization and clustering
    np.random.seed(42)
    sample_indices = np.random.choice(len(f_te), size=min(1500, len(f_te)), replace=False)
    X_sub = f_te[sample_indices]
    y_sub = y_te[sample_indices]

    # Dimensionality Reduction for Visualization & Density estimation (PCA 2D)
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_sub)

    # 1. Hierarchical Clustering (Agglomerative with Ward linkage)
    k_clusters = len(le.classes_)
    agg = AgglomerativeClustering(n_clusters=k_clusters, linkage='ward')
    agg_labels = agg.fit_predict(X_sub)

    # 2. Density-Based Clustering (DBSCAN)
    dbscan = DBSCAN(eps=2.5, min_samples=10)
    db_labels = dbscan.fit_predict(X_sub)

    # 3. K-Means
    kmeans = KMeans(n_clusters=k_clusters, random_state=42, n_init='auto')
    km_labels = kmeans.fit_predict(X_sub)

    sil_agg = float(silhouette_score(X_sub, agg_labels))
    sil_km = float(silhouette_score(X_sub, km_labels))
    n_noise = int(np.sum(db_labels == -1))
    n_db_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)

    cluster_stats = {
        "Agglomerative_Silhouette": round(sil_agg, 4),
        "KMeans_Silhouette": round(sil_km, 4),
        "DBSCAN_Clusters_Found": n_db_clusters,
        "DBSCAN_Noise_Points": n_noise,
        "PCA_Explained_Variance_Ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_]
    }
    with open(os.path.join(OUTPUT_DIR, "clustering_metrics.json"), "w") as f:
        json.dump(cluster_stats, f, indent=2)

    # Plot Clustering Projections
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    plt.style.use('dark_background')

    axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=agg_labels, cmap='tab20', alpha=0.7, s=15)
    axes[0].set_title(f"Hierarchical Agglomerative (Sil: {sil_agg:.2f})")
    axes[0].set_xlabel("PCA Component 1")
    axes[0].set_ylabel("PCA Component 2")

    scatter_db = axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=db_labels, cmap='plasma', alpha=0.7, s=15)
    axes[1].set_title(f"DBSCAN Density-Based ({n_db_clusters} Clusters, {n_noise} Noise)")
    axes[1].set_xlabel("PCA Component 1")

    axes[2].scatter(X_pca[:, 0], X_pca[:, 1], c=y_sub, cmap='tab20', alpha=0.7, s=15)
    axes[2].set_title("Ground Truth Activity Classes")
    axes[2].set_xlabel("PCA Component 1")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "clustering_analysis.png"), transparent=True)
    plt.close()
    logger.info(f"Clustering Complete: Hierarchical Sil: {sil_agg:.4f} | DBSCAN clusters: {n_db_clusters}")


# ==============================================================================
# MODULE 5: ASSOCIATION RULES LEARNING (Apriori Sequence Patterns)
# ==============================================================================
def run_association_rules_learning():
    """
    Implements Course Objectives for Association Rules:
    - Basic concepts: Support, Confidence, Lift
    - Apriori algorithm for mining sequential activity transition rules
      (e.g., Sitting -> Standing, Walking -> Stairs, Typing -> Drinking)
    """
    logger.info("Running Association Rules Learning (Activity Sequence Mining)...")
    csv_path = "data/processed/processed_full_dataset.csv"
    if not os.path.exists(csv_path):
        logger.warning(f"CSV {csv_path} not found. Skipping association rules.")
        return {}

    df = pd.read_csv(csv_path, usecols=['user_id', 'activity_name'])
    df['next_activity'] = df.groupby('user_id')['activity_name'].shift(-1)
    transitions = df[df['activity_name'] != df['next_activity']].dropna(subset=['next_activity'])
    
    total_transitions = len(transitions)
    item_counts = transitions['activity_name'].value_counts()
    pair_counts = transitions.groupby(['activity_name', 'next_activity']).size()

    rules = []
    # Compute Support, Confidence, Lift for frequent sequential transitions
    for (ant, con), count in pair_counts.items():
        if count >= 5: # Threshold for subject transitions
            support = count / total_transitions
            ant_support = item_counts[ant] / total_transitions
            con_support = transitions['next_activity'].value_counts()[con] / total_transitions
            confidence = count / item_counts[ant]
            lift = confidence / (con_support + 1e-8)

            rules.append({
                "Antecedent": ant,
                "Consequent": con,
                "Transition_Count": int(count),
                "Support": round(float(support), 4),
                "Confidence": round(float(confidence), 4),
                "Lift": round(float(lift), 2)
            })

    rules = sorted(rules, key=lambda r: (r['Confidence'], r['Support']), reverse=True)
    with open(os.path.join(OUTPUT_DIR, "association_rules.json"), "w") as f:
        json.dump(rules, f, indent=2)

    logger.info(f"Association Rules Mined: {len(rules)} rules.")
    for r in rules[:5]:
        logger.info(f"  {{{r['Antecedent']}}} -> {{{r['Consequent']}}} | Conf: {r['Confidence']:.3f} | Lift: {r['Lift']:.2f} | Supp: {r['Support']:.4f}")
    return rules


# ==============================================================================
# MAIN ORCHESTRATION PIPELINE
# ==============================================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    logger.info("===============================================================")
    logger.info("🚀 GESTURAI: FULL MACHINE LEARNING & PATTERN RECOGNITION SUITE")
    logger.info("===============================================================")

    # 1. Preprocessing & Data Loading
    X_tr, y_tr, X_te, y_te, le, scaler, sensors = load_and_preprocess()
    joblib.dump(le, 'data/processed/label_encoder.pkl')
    joblib.dump(scaler, 'data/processed/scaler.pkl')

    # 2. Extract ML Statistical Features (Data Reduction)
    f_tr, y_tr, f_te, y_te, feat_names, feat_scaler = extract_or_load_ml_features(X_tr, y_tr, X_te, y_te)
    joblib.dump(feat_scaler, 'data/processed/feat_scaler.pkl')

    # 3. Regression Module
    run_regression_module(X_tr, X_te)

    # 4. Classification Benchmark
    run_classification_benchmark(f_tr, y_tr, f_te, y_te, le)

    # 5. Train Production ML Ensemble
    train_production_ensemble(f_tr, y_tr, f_te, y_te, le, feat_names)

    # 6. Unsupervised Clustering
    run_clustering_module(f_te, y_te, le)

    # 7. Association Rules Learning
    run_association_rules_learning()

    logger.info("===============================================================")
    logger.info("✅ All Machine Learning & Pattern Recognition Modules Complete!")
    logger.info("===============================================================")

if __name__ == "__main__":
    main()
