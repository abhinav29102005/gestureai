"use client";

const IMPACT_BG: Record<string, { bg: string; fg: string }> = {
  Core: { bg: "#FFE600", fg: "#09090B" },
  High: { bg: "#A3E635", fg: "#09090B" },
  Applied: { bg: "#22D3EE", fg: "#09090B" },
};

const MODULES = [
  {
    category: "01. Data Pre-Processing & Scaling",
    headerBg: "#FFE600",
    items: [
      {
        title: "Data Cleaning & Sensor Integration",
        tag: "Core",
        desc: "Sanitizes 3.44M+ raw WISDM watch records, strips delimiter artifacts, and merges 100 Hz Accelerometer & Gyroscope streams into synchronized 8-axis tuples.",
      },
      {
        title: "Physics Layer (Resultant Magnitude)",
        tag: "High",
        desc: "Computes rotation-invariant magnitudes a_res = sqrt(ax²+ay²+az²) and g_res = sqrt(gx²+gy²+gz²) so activities generalize regardless of watch orientation.",
      },
      {
        title: "Subject-Independent Split & SMOTE",
        tag: "Core",
        desc: "80/20 subject-stratified split prevents identity leakage across train/test sets; StandardScaler + SMOTE balance minority activities.",
      },
    ],
  },
  {
    category: "02. Feature Extraction (159 Moments)",
    headerBg: "#22D3EE",
    items: [
      {
        title: "Time-Domain Statistical Moments",
        tag: "High",
        desc: "Extracts Mean, Median, Variance, Std Dev, Peak-to-Peak Range, IQR, MAD, RMS, 10th/25th/75th/90th percentiles, and first-order derivative jerk.",
      },
      {
        title: "Frequency-Domain FFT & Cross-Axis Corr",
        tag: "High",
        desc: "Computes rFFT spectral energy, peak spectral magnitude, spectral mean, and 7 cross-axis Pearson correlations across Accelerometer & Gyroscope.",
      },
    ],
  },
  {
    category: "03. Supervised Classification & Ensembles",
    headerBg: "#A3E635",
    items: [
      {
        title: "9-Algorithm Syllabus Benchmark",
        tag: "Core",
        desc: "Evaluates Logistic Regression, Gaussian Naive Bayes, K-NN, Linear SVM, Decision Tree, Random Forest, AdaBoost, HistGradientBoosting, and MLP.",
      },
      {
        title: "Production Ensemble (RF + HistGradientBoosting)",
        tag: "High",
        desc: "Weighted soft-voting ensemble (45% Bagging RF + 55% Boosting HGB) achieving 73.01% unseen-subject accuracy and 98.41% macro specificity.",
      },
    ],
  },
  {
    category: "04. Regression, Clustering & Apriori",
    headerBg: "#C084FC",
    items: [
      {
        title: "Polynomial Regression & L1/L2 Regularization",
        tag: "Applied",
        desc: "Predicts continuous kinetic resultant magnitude with Simple/Multiple Linear, Degree-2 Polynomial, Ridge (L2), and Lasso (L1) evaluated via RMSE, MAE, R², and Correlation.",
      },
      {
        title: "Hierarchical & DBSCAN Clustering + Apriori",
        tag: "Applied",
        desc: "Agglomerative Ward linkage & DBSCAN density clustering in PCA space, plus Apriori sequential rule mining (Support, Confidence, Lift).",
      },
    ],
  },
];

export default function ImprovementsView() {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.5rem" }}>
      <div className="card" style={{ background: "#09090B", color: "#FFE600" }}>
        <div className="mono" style={{ fontSize: "0.75rem", fontWeight: 800 }}>
          ARCHITECTURE OVERVIEW // CLASSICAL ML &amp; STATISTICAL PATTERN RECOGNITION
        </div>
        <div style={{ fontSize: "1.35rem", fontWeight: 900, color: "#FFFFFF", marginTop: 6 }}>
          Deep Learning CNN-LSTM Replaced with Transparent, Backend-Free ML Pipeline
        </div>
      </div>

      <div className="grid-2">
        {MODULES.map((mod) => (
          <div key={mod.category} className="card" style={{ padding: 0, overflow: "hidden" }}>
            <div
              style={{
                background: mod.headerBg,
                color: "#09090B",
                padding: "0.85rem 1.15rem",
                borderBottom: "3px solid var(--nb-border-color)",
                fontWeight: 900,
                fontSize: "0.95rem",
                textTransform: "uppercase",
              }}
            >
              {mod.category}
            </div>
            <div style={{ padding: "1.15rem", display: "flex", flexDirection: "column", gap: "0.9rem" }}>
              {mod.items.map((item) => {
                const badgeStyle = IMPACT_BG[item.tag] ?? IMPACT_BG.Core;
                return (
                  <div
                    key={item.title}
                    style={{
                      background: "var(--nb-paper)",
                      border: "2px solid var(--nb-border-color)",
                      boxShadow: "3px 3px 0px var(--nb-shadow-color)",
                      padding: "0.85rem 1rem",
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.5rem", marginBottom: 6 }}>
                      <span style={{ fontWeight: 800, fontSize: "0.9rem" }}>{item.title}</span>
                      <span
                        className="badge"
                        style={{ background: badgeStyle.bg, color: badgeStyle.fg, fontSize: "0.65rem" }}
                      >
                        {item.tag}
                      </span>
                    </div>
                    <p style={{ margin: 0, fontSize: "0.82rem", lineHeight: 1.5, color: "var(--nb-muted)", fontWeight: 500 }}>
                      {item.desc}
                    </p>
                  </div>
                );
              })}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
