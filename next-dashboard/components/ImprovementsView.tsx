"use client";
import { useEffect, useState } from "react";
import katex from "katex";
import { Download, FileText, Presentation, Sigma } from "lucide-react";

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

const FORMULAS: { section: string; accent: string; items: { name: string; tex: string; note: string }[] }[] = [
  {
    section: "1. Physics Layer & Preprocessing",
    accent: "#FFE600",
    items: [
      {
        name: "Resultant Magnitude (Rotation Invariance)",
        tex: String.raw`a_{res} = \sqrt{a_x^2 + a_y^2 + a_z^2}, \quad g_{res} = \sqrt{g_x^2 + g_y^2 + g_z^2}`,
        note: "Eliminates smartwatch orientation sensitivity across subjects.",
      },
      {
        name: "Z-Score Standardization & SMOTE Interpolation",
        tex: String.raw`z = \frac{x - \mu}{\sigma}, \quad x_{new} = x_i + \delta \cdot (x_{nn} - x_i), \; \delta \sim U(0,1)`,
        note: "Zero-mean unit-variance scaling fit strictly on train subjects; SMOTE balances minority classes.",
      },
    ],
  },
  {
    section: "2. Statistical & Frequency Feature Extraction",
    accent: "#22D3EE",
    items: [
      {
        name: "Time-Domain Kinematics (RMS, MAD, IQR)",
        tex: String.raw`\text{RMS} = \sqrt{\frac{1}{T}\sum_{t=1}^{T} x_t^2}, \quad \text{MAD} = \frac{1}{T}\sum_{t=1}^{T}|x_t - \bar{x}|, \quad \text{IQR} = Q_{75} - Q_{25}`,
        note: "Captures signal power, dispersion, and robust amplitude spread over 200-sample windows.",
      },
      {
        name: "FFT Spectral Energy & Cross-Axis Correlation",
        tex: String.raw`E_{\text{FFT}} = \frac{1}{T}\sum_{k} \left|\mathcal{F}(x)_k\right|^2, \quad \rho_{X,Y} = \frac{\mathbb{E}[(X-\mu_X)(Y-\mu_Y)]}{\sigma_X \sigma_Y + \epsilon}`,
        note: "Quantifies periodic cadence (walking, jogging, brushing) and inter-axis synergy.",
      },
    ],
  },
  {
    section: "3. Regression & Regularization (L1 / L2)",
    accent: "#A3E635",
    items: [
      {
        name: "Multiple & Polynomial Regression (Degree 2)",
        tex: String.raw`\hat{y} = \beta_0 + \sum_{j=1}^{p}\beta_j x_j + \sum_{j=1}^{p}\sum_{k=j}^{p}\beta_{jk} x_j x_k`,
        note: "Models non-linear interactions between tri-axial accelerometer components.",
      },
      {
        name: "Ridge (L2) & Lasso (L1) Objectives",
        tex: String.raw`\mathcal{L}_{\text{Ridge}} = \sum_{i=1}^{n}(y_i - \hat{y}_i)^2 + \lambda\sum_{j=1}^{p}\beta_j^2, \quad \mathcal{L}_{\text{Lasso}} = \sum_{i=1}^{n}(y_i - \hat{y}_i)^2 + \lambda\sum_{j=1}^{p}|\beta_j|`,
        note: "Shrinks collinear coefficients (L2) and enforces sparse feature selection (L1).",
      },
      {
        name: "Regression Metrics (RMSE, MAE, R²)",
        tex: String.raw`\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}, \quad \text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|, \quad R^2 = 1 - \frac{\sum(y_i-\hat{y}_i)^2}{\sum(y_i-\bar{y})^2}`,
        note: "Evaluated on held-out unseen subject sensor windows.",
      },
    ],
  },
  {
    section: "4. Classification, Ensembles & Evaluation",
    accent: "#C084FC",
    items: [
      {
        name: "Softmax Logistic Regression & Gaussian Naïve Bayes",
        tex: String.raw`P(y=c \mid x) = \frac{\exp(w_c^\top x + b_c)}{\sum_{k=1}^{K}\exp(w_k^\top x + b_k)}, \quad P(C \mid X) \propto P(C)\prod_{i=1}^{d}P(x_i \mid C)`,
        note: "Linear discriminative and probabilistic generative baselines.",
      },
      {
        name: "Gini Impurity & Soft-Voting Ensemble",
        tex: String.raw`I_G = 1 - \sum_{k=1}^{K} p_k^2, \quad P_{\text{ens}}(y \mid x) = 0.45\,P_{\text{RF}}(y \mid x) + 0.55\,P_{\text{HGB}}(y \mid x)`,
        note: "Combines Bagging (Random Forest) and Boosting (HistGradientBoosting).",
      },
      {
        name: "Sensitivity, Specificity, Precision & F1-Score",
        tex: String.raw`\text{Sens} = \frac{TP}{TP+FN}, \quad \text{Spec} = \frac{TN}{TN+FP}, \quad \text{Prec} = \frac{TP}{TP+FP}, \quad F_1 = \frac{2\cdot\text{Prec}\cdot\text{Sens}}{\text{Prec}+\text{Sens}}`,
        note: "Production ensemble achieves 73.28% Sensitivity and 98.41% Macro Specificity.",
      },
    ],
  },
  {
    section: "5. Clustering, Association Rules & XAI",
    accent: "#FB923C",
    items: [
      {
        name: "Hierarchical Ward Criterion & Silhouette Score",
        tex: String.raw`\Delta\text{ESS}_{AB} = \frac{n_A n_B}{n_A + n_B}\|\bar{x}_A - \bar{x}_B\|^2, \quad s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}`,
        note: "Measures cluster cohesion vs. separation in PCA-reduced feature space.",
      },
      {
        name: "Apriori Association Rules (Support, Confidence, Lift)",
        tex: String.raw`\text{Supp}(A\to B)=P(A\cap B), \quad \text{Conf}(A\to B)=\frac{P(A\cap B)}{P(A)}, \quad \text{Lift}(A\to B)=\frac{\text{Conf}(A\to B)}{P(B)}`,
        note: "Mines sequential activity transitions across all 51 subject timelines.",
      },
      {
        name: "Kinetic Energy Envelope & Dynamic Sensor Attribution",
        tex: String.raw`E_t = \sum_{s=1}^{8} x_{t,s}^2, \quad A_s = \frac{\text{Var}(x_s)\cdot I_{\text{Gini}}(s)}{\sum_{j=1}^{8}\text{Var}(x_j)\cdot I_{\text{Gini}}(j) + \epsilon}`,
        note: "Localizes peak motion milliseconds and quantifies per-channel contribution.",
      },
    ],
  },
];

function LatexBox({ tex }: { tex: string }) {
  const html = katex.renderToString(tex, {
    throwOnError: false,
    displayMode: true,
  });
  return (
    <div
      style={{
        background: "var(--nb-card)",
        border: "2px solid var(--nb-border-color)",
        padding: "0.75rem 0.9rem",
        overflowX: "auto",
        margin: "0.5rem 0",
      }}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}

export default function ImprovementsView() {
  const [verdictMd, setVerdictMd] = useState("");
  const [innovationMd, setInnovationMd] = useState("");
  const [activeReport, setActiveReport] = useState<"verdict" | "innovation">("verdict");

  useEffect(() => {
    Promise.all([
      fetch("/data/outputs/industrial_verdict_report.md").then((r) => (r.ok ? r.text() : "")),
      fetch("/data/outputs/innovation_and_ui_report.md").then((r) => (r.ok ? r.text() : "")),
    ])
      .then(([vMd, iMd]) => {
        setVerdictMd(vMd);
        setInnovationMd(iMd);
      })
      .catch(() => {});
  }, []);

  const activeReportText = activeReport === "verdict" ? verdictMd : innovationMd;
  const activeReportFilename =
    activeReport === "verdict" ? "industrial_verdict_report.md" : "innovation_and_ui_report.md";

  const downloadReport = () => {
    if (!activeReportText) return;
    const blob = new Blob([activeReportText], { type: "text/markdown;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = activeReportFilename;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.5rem" }}>
      {/* Pipeline Summary */}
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

      {/* ALL MATHEMATICAL FORMULAS */}
      <div className="card">
        <div className="card-title">
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
            <Sigma size={18} strokeWidth={2.8} />
            <span>Complete Mathematical Formulations (Course Syllabus)</span>
          </div>
          <span className="badge badge-accent" style={{ background: "#FFE600" }}>
            KATEX RENDERED
          </span>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
          {FORMULAS.map((group) => (
            <div
              key={group.section}
              style={{
                border: "2.5px solid var(--nb-border-color)",
                background: "var(--nb-paper)",
              }}
            >
              <div
                style={{
                  background: group.accent,
                  color: "#09090B",
                  padding: "0.6rem 1rem",
                  borderBottom: "2.5px solid var(--nb-border-color)",
                  fontWeight: 900,
                  fontSize: "0.88rem",
                  textTransform: "uppercase",
                }}
              >
                {group.section}
              </div>
              <div style={{ padding: "1rem", display: "flex", flexDirection: "column", gap: "0.9rem" }}>
                {group.items.map((f) => (
                  <div key={f.name}>
                    <div style={{ fontWeight: 800, fontSize: "0.85rem" }}>{f.name}</div>
                    <LatexBox tex={f.tex} />
                    <div style={{ fontSize: "0.78rem", color: "var(--nb-muted)", fontWeight: 600 }}>
                      {f.note}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* EMBEDDED PDF PRESENTATION VIEWER (WITH IMAGES) + DOWNLOADS */}
      <div className="card">
        <div className="card-title" style={{ flexWrap: "wrap" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "0.55rem" }}>
            <Presentation size={18} strokeWidth={2.6} />
            <span>Project Presentation (15 Slides PDF with Images)</span>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
            <a
              href="/GestureAI_Presentation.pdf"
              target="_blank"
              rel="noopener noreferrer"
              className="nb-btn nb-btn-cyan"
              style={{ textDecoration: "none" }}
            >
              <span>Open Full PDF</span>
            </a>
            <a
              href="/GestureAI_Presentation.pdf"
              download="GestureAI_Presentation.pdf"
              className="nb-btn nb-btn-lime"
              style={{ textDecoration: "none" }}
            >
              <Download size={15} strokeWidth={2.8} />
              <span>Download PDF</span>
            </a>
            <a
              href="/GestureAI_Presentation.pptx"
              download="GestureAI_Presentation.pptx"
              className="nb-btn"
              style={{ textDecoration: "none" }}
            >
              <Download size={15} strokeWidth={2.8} />
              <span>Download .PPTX</span>
            </a>
          </div>
        </div>

        <div
          style={{
            border: "3px solid var(--nb-border-color)",
            boxShadow: "5px 5px 0px var(--nb-shadow-color)",
            background: "#18181B",
            width: "100%",
            height: 640,
            overflow: "hidden",
          }}
        >
          <iframe
            src="/GestureAI_Presentation.pdf#view=FitH"
            title="GestureAI Presentation PDF"
            style={{ width: "100%", height: "100%", border: "none" }}
          />
        </div>
      </div>

      {/* INDUSTRIAL & INNOVATION REPORTS */}
      <div className="card">
        <div className="card-title" style={{ flexWrap: "wrap" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "0.55rem" }}>
            <FileText size={18} strokeWidth={2.6} />
            <span>Technical &amp; Evaluation Reports</span>
          </div>
          <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
            <button
              className={`nb-btn ${activeReport === "verdict" ? "nb-btn-lime" : "nb-btn-white"}`}
              onClick={() => setActiveReport("verdict")}
            >
              Industrial Verdict Report
            </button>
            <button
              className={`nb-btn ${activeReport === "innovation" ? "nb-btn-cyan" : "nb-btn-white"}`}
              onClick={() => setActiveReport("innovation")}
            >
              Innovation &amp; UI Report
            </button>
            <button className="nb-btn" onClick={downloadReport}>
              <Download size={15} strokeWidth={2.8} />
              <span>Download .MD</span>
            </button>
          </div>
        </div>

        <pre
          className="mono"
          style={{
            margin: 0,
            padding: "1.15rem",
            background: "var(--nb-paper)",
            border: "2.5px solid var(--nb-border-color)",
            whiteSpace: "pre-wrap",
            wordBreak: "break-word",
            fontSize: "0.8rem",
            lineHeight: 1.55,
            maxHeight: 460,
            overflowY: "auto",
          }}
        >
          {activeReportText || "Loading report..."}
        </pre>
      </div>
    </div>
  );
}
