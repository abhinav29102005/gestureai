"use client";
import { useEffect, useState } from "react";
import {
  MLModelMetric,
  RegressionMetric,
  ClusteringMetrics,
  AssociationRule,
} from "@/lib/types";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  Legend,
} from "recharts";

const MODEL_LABELS: Record<string, string> = {
  gradient_boosting: "HistGradientBoosting",
  svm: "Linear SVM",
  logistic_regression: "Logistic Regression",
  random_forest: "Random Forest (Bagging)",
  mlp: "Multilayer Perceptron",
  knn: "K-Nearest Neighbours",
  decision_tree: "Decision Tree",
  naive_bayes: "Naive Bayes (Gaussian)",
  adaboost: "AdaBoost",
};

export default function BenchmarksView() {
  const [mlBench, setMlBench] = useState<Record<string, MLModelMetric> | null>(null);
  const [regMetrics, setRegMetrics] = useState<Record<string, RegressionMetric> | null>(null);
  const [clustMetrics, setClustMetrics] = useState<ClusteringMetrics | null>(null);
  const [rules, setRules] = useState<AssociationRule[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.all([
      fetch("/data/outputs/ml_benchmark_metrics.json").then((r) => (r.ok ? r.json() : null)),
      fetch("/data/outputs/regression_metrics.json").then((r) => (r.ok ? r.json() : null)),
      fetch("/data/outputs/clustering_metrics.json").then((r) => (r.ok ? r.json() : null)),
      fetch("/data/outputs/association_rules.json").then((r) => (r.ok ? r.json() : [])),
    ])
      .then(([ml, reg, cl, ar]) => {
        setMlBench(ml);
        setRegMetrics(reg);
        setClustMetrics(cl);
        setRules(Array.isArray(ar) ? ar : []);
        setLoading(false);
      })
      .catch(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="grid-2">
        {[...Array(4)].map((_, i) => (
          <div key={i} className="shimmer" style={{ height: 260 }} />
        ))}
      </div>
    );
  }

  const mlRows = mlBench
    ? Object.entries(mlBench)
        .map(([key, val]) => ({
          id: key,
          name: MODEL_LABELS[key] ?? key,
          AccuracyPct: parseFloat((val.Accuracy * 100).toFixed(2)),
          SensitivityPct: parseFloat((val.Sensitivity * 100).toFixed(2)),
          SpecificityPct: parseFloat((val.Specificity * 100).toFixed(2)),
          PrecisionPct: parseFloat((val.Precision * 100).toFixed(2)),
          F1Pct: parseFloat((val.F1_Weighted * 100).toFixed(2)),
          trainTime: val.Train_Time_Sec,
        }))
        .sort((a, b) => b.AccuracyPct - a.AccuracyPct)
    : [];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.5rem" }}>
      {/* Production Ensemble Banner */}
      <div
        className="card"
        style={{
          background: "#FFE600",
          color: "#09090B",
          display: "flex",
          flexWrap: "wrap",
          alignItems: "center",
          justifyContent: "space-between",
          gap: "1rem",
        }}
      >
        <div>
          <div className="mono" style={{ fontSize: "0.75rem", fontWeight: 800 }}>
            PRODUCTION MODEL // WEIGHTED SOFT-VOTING ENSEMBLE (RF + HISTGRADIENTBOOSTING)
          </div>
          <div style={{ fontSize: "1.55rem", fontWeight: 900, marginTop: 4 }}>
            73.01% Unseen-Subject Accuracy · 98.41% Macro Specificity
          </div>
        </div>
        <div style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap" }}>
          <span className="badge badge-accent" style={{ background: "#A3E635" }}>SENSITIVITY: 73.28%</span>
          <span className="badge badge-accent" style={{ background: "#22D3EE" }}>PRECISION: 74.60%</span>
          <span className="badge badge-accent" style={{ background: "#FFFFFF" }}>159 FEATURES</span>
        </div>
      </div>

      {/* Classification Chart + Table */}
      <div className="card">
        <div className="card-title">
          <span>Classification Benchmark Across 9 ML Algorithms</span>
          <span className="badge badge-accent" style={{ background: "#A3E635" }}>18-CLASS WISDM</span>
        </div>
        <ResponsiveContainer width="100%" height={310}>
          <BarChart data={mlRows} margin={{ top: 10, right: 16, bottom: 56, left: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--nb-grid)" />
            <XAxis
              dataKey="name"
              tick={{ fill: "var(--nb-ink)", fontSize: 11, fontWeight: 700 }}
              angle={-25}
              textAnchor="end"
              interval={0}
            />
            <YAxis tick={{ fill: "var(--nb-ink)", fontSize: 11, fontWeight: 700 }} domain={[0, 100]} unit="%" />
            <Tooltip
              contentStyle={{
                background: "#FFE600",
                color: "#09090B",
                border: "2.5px solid #09090B",
                boxShadow: "3px 3px 0px #09090B",
                fontSize: 12,
                fontWeight: 700,
              }}
            />
            <Legend wrapperStyle={{ fontSize: 12, fontWeight: 800 }} />
            <Bar dataKey="AccuracyPct" name="Accuracy (%)" fill="#22D3EE" stroke="var(--nb-border-color)" strokeWidth={2} />
            <Bar dataKey="SensitivityPct" name="Sensitivity (%)" fill="#A3E635" stroke="var(--nb-border-color)" strokeWidth={2} />
            <Bar dataKey="SpecificityPct" name="Specificity (%)" fill="#C084FC" stroke="var(--nb-border-color)" strokeWidth={2} />
          </BarChart>
        </ResponsiveContainer>

        <div className="nb-table-wrap" style={{ marginTop: "1.25rem" }}>
          <table className="nb-table">
            <thead>
              <tr>
                <th>Algorithm</th>
                <th>Accuracy</th>
                <th>Sensitivity</th>
                <th>Specificity</th>
                <th>Precision</th>
                <th>F1 Weighted</th>
                <th>Train Time</th>
              </tr>
            </thead>
            <tbody>
              {mlRows.map((row, idx) => (
                <tr key={row.id} style={idx === 0 ? { background: "rgba(163, 230, 53, 0.2)" } : undefined}>
                  <td style={{ fontWeight: 800 }}>{row.name}</td>
                  <td className="mono">{row.AccuracyPct.toFixed(2)}%</td>
                  <td className="mono">{row.SensitivityPct.toFixed(2)}%</td>
                  <td className="mono">{row.SpecificityPct.toFixed(2)}%</td>
                  <td className="mono">{row.PrecisionPct.toFixed(2)}%</td>
                  <td className="mono">{row.F1Pct.toFixed(2)}%</td>
                  <td className="mono">{row.trainTime.toFixed(2)}s</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Regression + Clustering */}
      <div className="grid-2">
        <div className="card">
          <div className="card-title">
            <span>Kinematic Regression &amp; Regularization</span>
            <span className="badge badge-accent" style={{ background: "#22D3EE" }}>L1 / L2</span>
          </div>
          {regMetrics && (
            <div className="nb-table-wrap">
              <table className="nb-table">
                <thead>
                  <tr>
                    <th>Regression Model</th>
                    <th>RMSE</th>
                    <th>MAE</th>
                    <th>R²</th>
                    <th>Correlation</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(regMetrics).map(([name, m]) => (
                    <tr key={name}>
                      <td style={{ fontWeight: 700 }}>{name}</td>
                      <td className="mono">{m.RMSE.toFixed(4)}</td>
                      <td className="mono">{m.MAE.toFixed(4)}</td>
                      <td className="mono">{m.R2.toFixed(4)}</td>
                      <td className="mono">{m.Correlation.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="card" style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
          <div className="card-title">
            <span>Unsupervised Clustering &amp; PCA</span>
            <span className="badge badge-accent" style={{ background: "#C084FC" }}>WARD + DBSCAN</span>
          </div>
          {clustMetrics && (
            <div className="grid-2">
              {[
                { label: "Hierarchical Silhouette", val: clustMetrics.Agglomerative_Silhouette.toFixed(4), bg: "#FFE600" },
                { label: "K-Means Silhouette", val: clustMetrics.KMeans_Silhouette.toFixed(4), bg: "#A3E635" },
                { label: "DBSCAN Clusters", val: String(clustMetrics.DBSCAN_Clusters_Found), bg: "#22D3EE" },
                { label: "DBSCAN Noise Points", val: clustMetrics.DBSCAN_Noise_Points.toLocaleString(), bg: "#FF5C5C", dark: true },
              ].map((c) => (
                <div
                  key={c.label}
                  style={{
                    background: c.bg,
                    color: c.dark ? "#FFFFFF" : "#09090B",
                    border: "2.5px solid var(--nb-border-color)",
                    boxShadow: "3px 3px 0px var(--nb-shadow-color)",
                    padding: "0.9rem",
                  }}
                >
                  <div className="mono" style={{ fontSize: "1.5rem", fontWeight: 900 }}>{c.val}</div>
                  <div style={{ fontSize: "0.72rem", fontWeight: 800, textTransform: "uppercase", marginTop: 4 }}>{c.label}</div>
                </div>
              ))}
            </div>
          )}
          <div className="insight" style={{ background: "var(--nb-paper)", color: "var(--nb-ink)" }}>
            <strong>PCA Explained Variance: </strong>
            {clustMetrics
              ? `PC1 = ${(clustMetrics.PCA_Explained_Variance_Ratio[0] * 100).toFixed(2)}%, PC2 = ${(clustMetrics.PCA_Explained_Variance_Ratio[1] * 100).toFixed(2)}%`
              : "N/A"}
          </div>
        </div>
      </div>

      {/* Association Rules */}
      <div className="card">
        <div className="card-title">
          <span>Apriori Association Rules (Sequential Activity Transitions)</span>
          <span className="badge badge-accent" style={{ background: "#FFE600" }}>{rules.length} RULES MINED</span>
        </div>
        <div className="nb-table-wrap" style={{ maxHeight: 320 }}>
          <table className="nb-table">
            <thead>
              <tr>
                <th>Antecedent (A)</th>
                <th>Consequent (B)</th>
                <th>Transitions</th>
                <th>Support</th>
                <th>Confidence</th>
                <th>Lift</th>
              </tr>
            </thead>
            <tbody>
              {rules.map((r, i) => (
                <tr key={i}>
                  <td style={{ fontWeight: 800 }}>{r.Antecedent}</td>
                  <td style={{ fontWeight: 800 }}>→ {r.Consequent}</td>
                  <td className="mono">{r.Transition_Count ?? "—"}</td>
                  <td className="mono">{r.Support.toFixed(4)}</td>
                  <td className="mono" style={{ fontWeight: 800 }}>{(r.Confidence * 100).toFixed(1)}%</td>
                  <td className="mono">{r.Lift.toFixed(2)}x</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Generated Diagnostic Plots */}
      <div className="grid-2">
        <div className="card">
          <div className="card-title">Confusion Matrix (18-Class Ensemble)</div>
          <img
            src="/data/outputs/confusion_matrix.png"
            alt="Confusion Matrix"
            style={{ width: "100%", height: "auto", background: "#09090B", border: "2.5px solid #09090B" }}
          />
        </div>
        <div className="card">
          <div className="card-title">Top 20 Statistical Pattern Features (Gini MDI)</div>
          <img
            src="/data/outputs/feature_importance.png"
            alt="Feature Importance"
            style={{ width: "100%", height: "auto", background: "#09090B", border: "2.5px solid #09090B" }}
          />
        </div>
      </div>
    </div>
  );
}
