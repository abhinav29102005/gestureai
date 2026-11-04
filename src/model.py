"""
Machine Learning & Statistical Pattern Recognition Model Architecture
Replacing Deep Learning CNN-LSTM with classical ML models and feature engineering.
Course-aligned implementation: Preprocessing, Feature Extraction, Ensembles & Benchmarks.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
    ExtraTreesClassifier,
    AdaBoostClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

SENSOR_CHANNELS = ['x_acc', 'y_acc', 'z_acc', 'res_acc', 'x_gyro', 'y_gyro', 'z_gyro', 'res_gyro']

def extract_window_features(X, return_feature_names=False):
    """
    Extracts comprehensive time-domain and frequency-domain statistical features
    from 3D sensor windows (N, WindowSize, Channels) or 2D window (WindowSize, Channels).
    
    Statistical Pattern Recognition features extracted:
    - Central tendency: Mean, Median
    - Dispersion: Standard Deviation, Variance, Range (Peak-to-Peak), IQR, MAD
    - Extremes & Percentiles: Min, Max, 10th percentile, 90th percentile
    - Magnitude & Energy: Root Mean Square (RMS), Signal Energy
    - Dynamics & Jerk: First-order differential mean and standard deviation
    - Frequency Domain: Fast Fourier Transform (FFT) energy, max spectral peak, spectral mean
    - Cross-Axis Correlations: Spatial sensor synergy (Acc X-Y, X-Z, Y-Z, Gyro X-Y, X-Z, Y-Z, AccRes-GyroRes)
    """
    single_window = False
    if X.ndim == 2:
        single_window = True
        X = np.expand_dims(X, axis=0) # shape: (1, T, C)
        
    N, T, C = X.shape
    
    # 1. Central Tendency & Dispersion
    mean = np.mean(X, axis=1)                          # (N, C)
    std = np.std(X, axis=1)                            # (N, C)
    var = std ** 2                                     # (N, C)
    max_v = np.max(X, axis=1)                          # (N, C)
    min_v = np.min(X, axis=1)                          # (N, C)
    ptp = max_v - min_v                                # (N, C) Range
    median = np.median(X, axis=1)                      # (N, C)
    rms = np.sqrt(np.mean(X**2, axis=1))               # (N, C)
    
    # Percentiles
    p10 = np.percentile(X, 10, axis=1)
    p25 = np.percentile(X, 25, axis=1)
    p75 = np.percentile(X, 75, axis=1)
    p90 = np.percentile(X, 90, axis=1)
    iqr = p75 - p25                                    # Interquartile Range
    mad = np.mean(np.abs(X - mean[:, None, :]), axis=1)# Mean Absolute Deviation
    
    # Dynamics (Jerk / Angular Acceleration derivative)
    diff = np.diff(X, axis=1)
    diff_mean = np.mean(np.abs(diff), axis=1)
    diff_std = np.std(diff, axis=1)
    
    # Frequency domain via FFT
    fft_vals = np.abs(np.fft.rfft(X, axis=1))          # (N, T//2 + 1, C)
    fft_energy = np.sum(fft_vals**2, axis=1) / T
    fft_mean = np.mean(fft_vals, axis=1)
    fft_max = np.max(fft_vals, axis=1)
    
    # Cross-axis correlations:
    # 0:x_acc, 1:y_acc, 2:z_acc, 3:res_acc, 4:x_gyro, 5:y_gyro, 6:z_gyro, 7:res_gyro
    pairs = [
        (0, 1, "corr_acc_xy"),
        (0, 2, "corr_acc_xz"),
        (1, 2, "corr_acc_yz"),
        (4, 5, "corr_gyro_xy"),
        (4, 6, "corr_gyro_xz"),
        (5, 6, "corr_gyro_yz"),
        (3, 7, "corr_res_acc_gyro"),
    ]
    corrs = []
    for i, j, _ in pairs:
        num = np.mean((X[:, :, i] - mean[:, [i]]) * (X[:, :, j] - mean[:, [j]]), axis=1)
        den = std[:, i] * std[:, j] + 1e-8
        corrs.append((num / den)[:, None])
    corr_feats = np.hstack(corrs)
    
    feature_matrix = np.hstack([
        mean, std, var, max_v, min_v, ptp, median, rms,
        p10, p25, p75, p90, iqr, mad,
        diff_mean, diff_std,
        fft_energy, fft_mean, fft_max,
        corr_feats
    ])
    
    if single_window:
        feature_matrix = feature_matrix[0]
        
    if return_feature_names:
        names = []
        stat_names = [
            'mean', 'std', 'var', 'max', 'min', 'ptp', 'median', 'rms',
            'p10', 'p25', 'p75', 'p90', 'iqr', 'mad',
            'diff_mean', 'diff_std',
            'fft_energy', 'fft_mean', 'fft_max'
        ]
        for s in stat_names:
            for c_idx in range(C):
                channel_name = SENSOR_CHANNELS[c_idx] if c_idx < len(SENSOR_CHANNELS) else f"ch_{c_idx}"
                names.append(f"{channel_name}_{s}")
        for _, _, p_name in pairs:
            names.append(p_name)
        return feature_matrix, names
        
    return feature_matrix


def get_ml_model_catalog(random_state=42):
    """
    Returns an aligned dictionary of ML models according to course syllabus:
    - Logistic Regression
    - Naïve Bayes
    - K-Nearest Neighbours (K-NN)
    - Support Vector Machine (Linear SVM)
    - Tree based methods: Decision Tree
    - Bagging: Random Forests
    - Boosting: AdaBoost
    - Boosting: Gradient Boosting (HistGradientBoosting / XGBoost equivalent)
    - Multilayer Perceptron (ANN)
    """
    return {
        'logistic_regression': LogisticRegression(max_iter=300, C=1.0, random_state=random_state),
        'naive_bayes': GaussianNB(),
        'knn': KNeighborsClassifier(n_neighbors=5, weights='distance', n_jobs=-1),
        'svm': LinearSVC(C=0.1, max_iter=2000, random_state=random_state),
        'decision_tree': DecisionTreeClassifier(max_depth=16, min_samples_split=10, random_state=random_state),
        'random_forest': RandomForestClassifier(n_estimators=150, max_depth=22, min_samples_split=6, n_jobs=-1, random_state=random_state),
        'adaboost': AdaBoostClassifier(n_estimators=50, random_state=random_state),
        'gradient_boosting': HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, min_samples_leaf=20, random_state=random_state),
        'mlp': MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=200, early_stopping=True, random_state=random_state),
    }


class GestureMLClassifier(BaseEstimator, ClassifierMixin):
    """
    High-Performance Industrial Machine Learning Classifier for Gesture Recognition.
    Ensemble of Bagging (Random Forest) and Boosting (HistGradientBoosting).
    Provides probability outputs, feature importances, and sensor channel attributions.
    """
    def __init__(self, n_estimators=150, max_depth=22, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.rf = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=6,
            n_jobs=-1,
            random_state=self.random_state
        )
        self.hgb = HistGradientBoostingClassifier(
            max_iter=self.n_estimators,
            learning_rate=0.1,
            min_samples_leaf=20,
            random_state=self.random_state
        )
        self.classes_ = None
        self.feature_names_ = None
        self.feature_importances_ = None

    def fit(self, X_raw_or_feat, y, is_extracted=False):
        if not is_extracted:
            X_feat, self.feature_names_ = extract_window_features(X_raw_or_feat, return_feature_names=True)
        else:
            X_feat = X_raw_or_feat

        X_scaled = self.scaler.fit_transform(X_feat)
        self.classes_ = np.unique(y)
        
        self.rf.fit(X_scaled, y)
        self.hgb.fit(X_scaled, y)
        
        self.feature_importances_ = self.rf.feature_importances_
        return self

    def predict_proba(self, X_raw_or_feat, is_extracted=False):
        if not is_extracted:
            X_feat = extract_window_features(X_raw_or_feat)
        else:
            X_feat = X_raw_or_feat
            
        if X_feat.ndim == 1:
            X_feat = X_feat.reshape(1, -1)
            
        X_scaled = self.scaler.transform(X_feat)
        p_rf = self.rf.predict_proba(X_scaled)
        p_hgb = self.hgb.predict_proba(X_scaled)
        # Weighted soft voting ensemble (45% RF, 55% Gradient Boosting)
        return 0.45 * p_rf + 0.55 * p_hgb

    def predict(self, X_raw_or_feat, is_extracted=False):
        probs = self.predict_proba(X_raw_or_feat, is_extracted=is_extracted)
        return self.classes_[np.argmax(probs, axis=1)]

    def get_sensor_channel_attributions(self):
        """
        Aggregates Gini feature importances across statistical features for each of
        the 8 physical sensor channels to provide transparent explainability.
        """
        if self.feature_importances_ is None:
            return {s: 1.0 / len(SENSOR_CHANNELS) for s in SENSOR_CHANNELS}
            
        channel_importance = {s: 0.0 for s in SENSOR_CHANNELS}
        _, names = extract_window_features(np.zeros((1, 200, 8)), return_feature_names=True)
        
        for name, imp in zip(names, self.feature_importances_):
            matched = False
            for s in SENSOR_CHANNELS:
                if name.startswith(s + "_"):
                    channel_importance[s] += imp
                    matched = True
                    break
            if not matched:
                # Cross-channel correlation features
                if "acc" in name and "gyro" in name:
                    channel_importance['res_acc'] += imp * 0.5
                    channel_importance['res_gyro'] += imp * 0.5
                elif "acc" in name:
                    channel_importance['res_acc'] += imp
                elif "gyro" in name:
                    channel_importance['res_gyro'] += imp
                    
        total = sum(channel_importance.values()) + 1e-8
        return {s: channel_importance[s] / total for s in SENSOR_CHANNELS}

    def save(self, filepath="models/best_model.joblib"):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)

    @classmethod
    def load(cls, filepath="models/best_model.joblib"):
        return joblib.load(filepath)
