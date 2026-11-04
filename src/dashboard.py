import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import json
import time
import os

# --- UI CONFIG ---
st.set_page_config(page_title="GesturAI ML Suite - Machine Learning & Statistical Pattern Recognition", layout="wide")
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;600;900&display=swap');
    * { font-family: 'Outfit', sans-serif; }
    .stApp { background: #0b0e14; color: #ffffff; }
    .card { background: #161b22; border-radius: 12px; padding: 20px; border: 1px solid #30363d; margin-bottom: 20px; box-shadow: 0 4px 6px rgba(0,0,0,0.4); }
    .stat-val { font-size: 2.2rem; font-weight: 900; color: #00f2fe; }
    .stat-label { font-size: 0.8rem; color: #8b949e; text-transform: uppercase; letter-spacing: 2px; }
    .theory-section { margin-bottom: 30px; padding: 18px; border-left: 4px solid #58a6ff; background: #0d1117; border-radius: 6px; }
    </style>
""", unsafe_allow_html=True)

# --- STATE ---
if 'frame_idx' not in st.session_state: st.session_state.frame_idx = 0
if 'active' not in st.session_state: st.session_state.active = False

# --- SIDEBAR ---
with st.sidebar:
    st.title("GESTURAI ML SUITE")
    st.caption("Machine Learning & Statistical Pattern Recognition")
    res_dir = "data/results"
    try:
        res_files = [f for f in os.listdir(res_dir) if f.endswith(".parquet")]
        subjects = sorted([f.split("_")[1].replace(".parquet", "") for f in res_files])
    except:
        subjects = []
    
    subject = st.selectbox("SUBJECT ID", subjects) if subjects else None
    latency = st.slider("SIMULATION SPEED (DELAY MS)", 1, 500, 20)
    
    st.divider()
    if st.button("START ANALYSIS", use_container_width=True, type="primary"):
        st.session_state.active = True
    if st.button("TERMINATE", use_container_width=True):
        st.session_state.active = False
    if st.button("RESET TIMELINE", use_container_width=True):
        st.session_state.frame_idx = 0; st.session_state.active = False

    st.divider()
    st.markdown("### SYSTEM BENCHMARKS")
    
    global_stats = {}
    try:
        with open(os.path.join(res_dir, "global_stats.json"), "r") as f:
            global_stats = json.load(f)
    except:
        pass
        
    st.markdown(f"""
        <div class='card' style='padding:10px; margin-bottom:10px;'>
            <div class='stat-label' style='font-size:0.6rem;'>Active Model</div>
            <div class='stat-val' style='font-size:1.2rem; color:#7ee787'>Ensemble (RF + HGB)</div>
        </div>
        <div class='card' style='padding:10px; margin-bottom:10px;'>
            <div class='stat-label' style='font-size:0.6rem;'>Test Accuracy (Unseen Subs)</div>
            <div class='stat-val' style='font-size:1.4rem; color:#00f2fe'>73.0%</div>
        </div>
        <div class='card' style='padding:10px; margin-bottom:10px;'>
            <div class='stat-label' style='font-size:0.6rem;'>Specificity (Macro)</div>
            <div class='stat-val' style='font-size:1.4rem; color:#a78bfa'>98.4%</div>
        </div>
        <div class='card' style='padding:10px; margin-bottom:10px;'>
            <div class='stat-label' style='font-size:0.6rem;'>Processed Windows</div>
            <div class='stat-val' style='font-size:1.4rem;'>{global_stats.get('totalFrames', 34326):,}</div>
        </div>
    """, unsafe_allow_html=True)

# --- DATA LOADING ---
@st.cache_data
def load_sub_data(sub_id):
    if not sub_id: return []
    p_path = f"{res_dir}/sub_{sub_id}.parquet"
    if os.path.exists(p_path):
        df = pd.read_parquet(p_path)
        return df.to_dict('records')
    return []

full_data = load_sub_data(subject)

st.markdown("<h1 style='text-align: center; color: #ffffff;'>GESTURAI MACHINE LEARNING SUITE</h1>", unsafe_allow_html=True)
st.markdown("<h4 style='text-align: center; color: #00f2fe; margin-bottom: 2rem;'>STATISTICAL PATTERN RECOGNITION & ENSEMBLE LEARNING</h4>", unsafe_allow_html=True)

# --- MASTER TABS ---
tab_analysis, tab_benchmark, tab_reg_clust, tab_subject, tab_theory, tab_global = st.tabs([
    "LIVE ML INFERENCE",
    "CLASSIFICATION BENCHMARK",
    "REGRESSION, CLUSTERING & RULES",
    "SUBJECT PROFILE",
    "COURSE THEORY & METHODOLOGY",
    "GLOBAL INTELLIGENCE"
])

# ------------------------------------------------------------------------------
# TAB 1: LIVE ML INFERENCE
# ------------------------------------------------------------------------------
with tab_analysis:
    if st.session_state.active:
        c1, c2, c3 = st.columns(3)
        act_card = c1.empty(); conf_card = c2.empty(); win_card = c3.empty()
        
        l_col, r_col = st.columns([2, 1])
        with l_col: sig_view = st.empty(); gauge_view = st.empty()
        with r_col: attn_view = st.empty(); xai_view = st.empty()

        for i in range(st.session_state.frame_idx, len(full_data)):
            if not st.session_state.active: break
            frame = full_data[i]
            
            act_card.markdown(f"<div class='card'><div class='stat-label'>Predicted Gesture</div><div class='stat-val' style='color:#7ee787'>{frame['activity']}</div></div>", unsafe_allow_html=True)
            conf_card.markdown(f"<div class='card'><div class='stat-label'>ML Confidence</div><div class='stat-val'>{frame['confidence']*100:.1f}%</div></div>", unsafe_allow_html=True)
            win_card.markdown(f"<div class='card'><div class='stat-label'>Window Index</div><div class='stat-val'>{i}</div></div>", unsafe_allow_html=True)
            
            df_win = pd.DataFrame(np.vstack(frame['raw_window']), columns=['AX','AY','AZ','AR','GX','GY','GZ','GR'])
            sig_view.plotly_chart(px.line(df_win, template="plotly_dark", height=450, title="8-AXIS MULTIMODAL SENSOR STREAM").update_layout(margin=dict(l=0,r=0,t=40,b=40)), use_container_width=True, key=f"s_{i}")
            gauge_view.plotly_chart(go.Figure(go.Indicator(mode="gauge+number", value=frame['confidence']*100, gauge={'bar':{'color':"#00f2fe"}, 'axis':{'range':[0,100]}})).update_layout(height=250, margin=dict(l=10,r=10,t=50,b=10), template="plotly_dark"), use_container_width=True, key=f"g_{i}")
            attn_view.plotly_chart(px.imshow(np.array(frame['attention']).reshape(1,-1), color_continuous_scale='Magma', template="plotly_dark", title="KINETIC ENERGY ENVELOPE").update_layout(height=200, margin=dict(l=0,r=0,t=40,b=0), coloraxis_showscale=False), use_container_width=True, key=f"a_{i}")
            xai_view.plotly_chart(px.bar(x=df_win.columns, y=frame['local_imp'], template="plotly_dark", title="DYNAMIC SENSOR ATTRIBUTION", color_discrete_sequence=['#58a6ff']).update_layout(height=500, margin=dict(l=0,r=0,t=40,b=0)), use_container_width=True, key=f"x_{i}")
            
            st.session_state.frame_idx = i
            time.sleep(latency / 1000.0)
    else:
        st.info("System Ready. Select a Subject and click START ANALYSIS in the sidebar to simulate streaming ML inference.")

# ------------------------------------------------------------------------------
# TAB 2: CLASSIFICATION BENCHMARK & EVALUATION
# ------------------------------------------------------------------------------
with tab_benchmark:
    st.header("COURSE CLASSIFICATION BENCHMARK & EVALUATION")
    st.markdown("Evaluating all standard Machine Learning classification algorithms on subject-independent sensor test partitions.")
    
    # Load ML Benchmark Metrics
    bm_path = "data/outputs/ml_benchmark_metrics.json"
    if os.path.exists(bm_path):
        with open(bm_path, "r") as f:
            bm_data = json.load(f)
        df_bm = pd.DataFrame(bm_data).T
        
        # Display Table
        st.subheader("Performance Comparison Across Classification Models")
        st.dataframe(df_bm.style.highlight_max(axis=0, color="#1e3a8a"), use_container_width=True)
        
        # Plot Bar Chart
        if os.path.exists("data/outputs/model_comparison.png"):
            st.image("data/outputs/model_comparison.png", caption="Model Comparison: Accuracy, Sensitivity (Recall), and Specificity")
    else:
        st.warning("Benchmark metrics file not found. Run main.py training to generate.")

    st.divider()
    col_cm, col_fi = st.columns(2)
    with col_cm:
        st.subheader("Ensemble Confusion Matrix (18 Classes)")
        if os.path.exists("data/outputs/confusion_matrix.png"):
            st.image("data/outputs/confusion_matrix.png", use_container_width=True)
    with col_fi:
        st.subheader("Statistical Pattern Feature Importance")
        if os.path.exists("data/outputs/feature_importance.png"):
            st.image("data/outputs/feature_importance.png", use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 3: REGRESSION, CLUSTERING & ASSOCIATION RULES
# ------------------------------------------------------------------------------
with tab_reg_clust:
    st.header("REGRESSION, CLUSTERING & ASSOCIATION RULES")
    
    # --- REGRESSION SECTION ---
    st.subheader("1. Kinematic Resultant Regression & Regularization")
    st.markdown(r"""
    Predicting continuous resultant kinematic magnitude $a_{res} = \sqrt{a_x^2 + a_y^2 + a_z^2}$ from multi-axis accelerometer signals.
    Evaluated with **RMSE, MAE, Pearson Correlation, and R²** alongside **Ridge (L2)** and **Lasso (L1)** Regularization.
    """)
    reg_path = "data/outputs/regression_metrics.json"
    if os.path.exists(reg_path):
        with open(reg_path, "r") as f:
            reg_data = json.load(f)
        st.dataframe(pd.DataFrame(reg_data).T, use_container_width=True)
    if os.path.exists("data/outputs/regression_evaluation.png"):
        st.image("data/outputs/regression_evaluation.png", caption="True vs. Predicted Kinematic Intensity Across Regression Models", use_container_width=True)
        
    st.divider()
    
    # --- CLUSTERING SECTION ---
    st.subheader("2. Unsupervised Pattern Clustering (Hierarchical & Density-Based)")
    st.markdown("""
    Unsupervised structural discovery in the high-dimensional statistical feature space:
    - **Hierarchical Clustering**: Agglomerative clustering with Ward Linkage to group activity archetypes.
    - **Density-Based Methods**: DBSCAN to isolate dense behavioral clusters and motion noise artifacts.
    - **K-Means**: Centroid-based clustering.
    """)
    clust_path = "data/outputs/clustering_metrics.json"
    if os.path.exists(clust_path):
        with open(clust_path, "r") as f:
            clust_data = json.load(f)
        c_c1, c_c2, c_c3, c_c4 = st.columns(4)
        c_c1.metric("Hierarchical Silhouette", clust_data.get("Agglomerative_Silhouette", "N/A"))
        c_c2.metric("K-Means Silhouette", clust_data.get("KMeans_Silhouette", "N/A"))
        c_c3.metric("DBSCAN Dense Clusters", clust_data.get("DBSCAN_Clusters_Found", "N/A"))
        c_c4.metric("DBSCAN Noise Outliers", clust_data.get("DBSCAN_Noise_Points", "N/A"))
    if os.path.exists("data/outputs/clustering_analysis.png"):
        st.image("data/outputs/clustering_analysis.png", caption="2D PCA Visualizations: Hierarchical vs. DBSCAN vs. Ground Truth", use_container_width=True)

    st.divider()

    # --- ASSOCIATION RULES SECTION ---
    st.subheader("3. Association Rules Learning (Activity Sequence Mining)")
    st.markdown(r"""
    Mining frequent sequential behavioral transition rules using the **Apriori Algorithm**.
    Calculates **Support**, **Confidence**, and **Lift** for gesture transition pairs $\{A\} \rightarrow \{B\}$.
    """)
    ar_path = "data/outputs/association_rules.json"
    if os.path.exists(ar_path):
        with open(ar_path, "r") as f:
            ar_data = json.load(f)
        st.dataframe(pd.DataFrame(ar_data), use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 4: SUBJECT PROFILE
# ------------------------------------------------------------------------------
with tab_subject:
    st.header(f"SUBJECT PROFILE: {subject}")
    df_s = pd.DataFrame(full_data)

    sub_avg_conf = df_s['confidence'].mean() * 100 if 'confidence' in df_s.columns and len(df_s) > 0 else 0.0
    sc_1, sc_2, sc_3 = st.columns(3)
    sc_1.markdown(f"<div class='card' style='border-left: 4px solid #f0883e;'><div class='stat-label'>Avg ML Confidence</div><div class='stat-val' style='color:#f0883e'>{sub_avg_conf:.1f}%</div><div class='stat-label'>Subject {subject}</div></div>", unsafe_allow_html=True)
    sc_2.markdown(f"<div class='card' style='border-left: 4px solid #00f2fe;'><div class='stat-label'>Total Windows</div><div class='stat-val' style='color:#00f2fe'>{len(df_s)}</div><div class='stat-label'>Inference Frames</div></div>", unsafe_allow_html=True)
    top_act = df_s['activity'].mode()[0] if 'activity' in df_s.columns and len(df_s) > 0 else 'N/A'
    sc_3.markdown(f"<div class='card' style='border-left: 4px solid #7ee787;'><div class='stat-label'>Top Activity</div><div class='stat-val' style='color:#7ee787; font-size:1.6rem;'>{top_act}</div><div class='stat-label'>Most Frequent</div></div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1: st.plotly_chart(px.pie(df_s, names="activity", title="ACTIVITY PROFILE", template="plotly_dark", hole=0.4), use_container_width=True)
    with col2: st.plotly_chart(px.histogram(df_s, x="activity", y="confidence", histfunc="avg", title="GESTURE CLARITY", template="plotly_dark"), use_container_width=True)
    
    st.subheader("FULL SESSION GESTURE CHRONOLOGY")
    st.plotly_chart(px.scatter(df_s, x=df_s.index, y="activity", color="confidence", title="TEMPORAL SEQUENCE", template="plotly_dark"), use_container_width=True)

    # Sensor Attribution Breakdown
    st.divider()
    st.subheader("SENSOR ATTRIBUTION PROFILE")
    sensor_names = ['AccX','AccY','AccZ','AccRes','GyroX','GyroY','GyroZ','GyroRes']
    if 'local_imp' in df_s.columns and len(df_s) > 0:
        imp_matrix = np.array(df_s['local_imp'].tolist())
        mean_attr = imp_matrix.mean(axis=0)
        fig_sa = go.Figure(go.Bar(x=sensor_names, y=mean_attr.tolist(), marker_color=['#58a6ff','#58a6ff','#58a6ff','#7ee787','#f0883e','#f0883e','#f0883e','#00f2fe']))
        fig_sa.update_layout(template='plotly_dark', height=350, title=f'Mean Sensor Attribution — Subject {subject}', yaxis_title='Normalized Attribution', margin=dict(l=40,r=20,t=50,b=40))
        st.plotly_chart(fig_sa, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 5: THEORY & COURSE METHODOLOGY
# ------------------------------------------------------------------------------
with tab_theory:
    st.header("THEORETICAL FOUNDATIONS & COURSE METHODOLOGY")
    st.markdown("Detailed syllabus coverage of the Machine Learning and Statistical Pattern Recognition curriculum implemented in GesturAI.")

    # 1. Introduction & Types of ML
    with st.expander("1. Introduction to Machine Learning & Paradigms", expanded=True):
        st.markdown("""
        - **Supervised Learning**: Training models on labeled sensor windows $(X, y)$ to map 8-axis inertial dynamics to 18 distinct human activity classes.
        - **Unsupervised Learning**: Discovering intrinsic geometric clustering and density structures (Agglomerative Hierarchical & DBSCAN) without ground-truth labels.
        - **Semi-Supervised & Transfer Learning**: Utilizing uncalibrated device recordings to adapt cross-subject representations.
        - **Reinforcement Learning**: Continuous feedback loop optimization for wearable energy harvesting and adaptive sampling rate management.
        """)

    # 2. Data Pre-processing
    with st.expander("2. Data Pre-processing & Feature Scaling"):
        st.markdown("""
        - **Data Cleaning**: Discarding corrupt frames, stripping delimiter noise, resolving missing sensor readings.
        - **Data Integration**: Temporal index alignment merging accelerometer ($100\\text{ Hz}$) and gyroscope ($100\\text{ Hz}$) channels into unified 8-axis tuples.
        - **Data Transformation (Physics Layer)**:
        """)
        st.latex(r"a_{res} = \sqrt{a_x^2 + a_y^2 + a_z^2}, \quad g_{res} = \sqrt{g_x^2 + g_y^2 + g_z^2}")
        st.markdown("""
        - **Data Reduction & Feature Extraction**: Reducing 200-sample raw signal arrays into 159 high-yield statistical moments (Mean, Variance, Skewness, Kurtosis, RMS, Interquartile Range, FFT energy, spectral peak, cross-axis Pearson correlations).
        - **Feature Scaling**: Standardization via Z-score normalization:
        """)
        st.latex(r"z = \frac{x - \mu}{\sigma}")
        st.markdown("""
        - **Subject-Independent Splitting**: Partitioning 80% subjects for training and 20% subjects for testing, ensuring zero identity leakage across train and test sets.
        - **Class Balancing (SMOTE)**: Synthetic Minority Over-sampling Technique to balance under-represented gestures.
        """)

    # 3. Regression & Regularization
    with st.expander("3. Regression Models & Regularization Methods"):
        st.markdown("""
        - **Linear & Multiple Linear Regression**:
        """)
        st.latex(r"\hat{y} = \beta_0 + \sum_{j=1}^{p} \beta_j x_j")
        st.markdown("""
        - **Polynomial Regression (Degree 2)**: Capturing non-linear kinematic interactions between physical sensor axes:
        """)
        st.latex(r"\hat{y} = \beta_0 + \sum_{j=1}^{p} \beta_j x_j + \sum_{j=1}^{p}\sum_{k=j}^{p} \beta_{jk} x_j x_k")
        st.markdown("""
        - **Ridge Regularization (L2 Penalty)**: Shrinks coefficients to mitigate multicollinearity:
        """)
        st.latex(r"\mathcal{L}_{Ridge} = \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 + \lambda \sum_{j=1}^{p} \beta_j^2")
        st.markdown("""
        - **Lasso Regularization (L1 Penalty)**: Induces sparsity for automated feature selection:
        """)
        st.latex(r"\mathcal{L}_{Lasso} = \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 + \lambda \sum_{j=1}^{p} |\beta_j|")
        st.markdown("""
        - **Evaluation Metrics**:
        """)
        st.latex(r"\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}, \quad \text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|, \quad R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}")

    # 4. Classification
    with st.expander("4. Classification & Ensemble Learning"):
        st.markdown(r"""
        - **Logistic Regression**: Multinomial Softmax modeling linear decision boundaries.
        - **Naïve Bayes**: Probabilistic classifier assuming conditional feature independence: $P(C|X) \propto P(C)\prod P(x_i|C)$.
        - **K-Nearest Neighbours (K-NN)**: Non-parametric instance-based voting using Euclidean distance in feature space.
        - **Support Vector Machine (SVM)**: Maximum-margin hyperplanes with convex quadratic optimization.
        - **Decision Trees**: Recursive greedy binary splitting using Gini Impurity $I_G = 1 - \sum p_i^2$.
        - **Bagging (Random Forests)**: Bootstrap aggregation of decorrelated deep decision trees to minimize model variance.
        - **Boosting (AdaBoost & HistGradientBoosting)**: Sequential additive modeling where each estimator corrects previous pseudo-residuals, yielding state-of-the-art accuracy.
        """)

    # 5. Classification Metrics
    with st.expander("5. Evaluating Classification Models Performance"):
        st.markdown("""
        For each activity class $i$ against all other classes:
        - **Sensitivity / Recall**: True Positive Rate (completeness)
        """)
        st.latex(r"\text{Sensitivity} = \frac{TP}{TP + FN}")
        st.markdown("""
        - **Specificity**: True Negative Rate (correct rejection of other gestures)
        """)
        st.latex(r"\text{Specificity} = \frac{TN}{TN + FP}")
        st.markdown("""
        - **Precision**: Positive Predictive Value (accuracy of positive predictions)
        """)
        st.latex(r"\text{Precision} = \frac{TP}{TP + FP}")
        st.markdown("""
        - **F1-Score**: Harmonic mean of Precision and Recall
        """)
        st.latex(r"F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}")

    # 6. Clustering
    with st.expander("6. Unsupervised Clustering Methods"):
        st.markdown(r"""
        - **Hierarchical Agglomerative Clustering**: Bottom-up merging using Ward's minimum variance criterion:
        """)
        st.latex(r"\Delta \text{ESS}_{AB} = \frac{n_A n_B}{n_A + n_B} \|\bar{x}_A - \bar{x}_B\|^2")
        st.markdown(r"""
        - **Density-Based Clustering (DBSCAN)**: Identifies arbitrarily shaped clusters by connecting core points within distance $\epsilon$ containing at least $\text{MinPts}$ neighbors, classifying isolated motion spikes as noise.
        """)

    # 7. Association Rules
    with st.expander("7. Association Rules Learning (Apriori Algorithm)"):
        st.markdown(r"""
        Mining frequent sequential transition rules $\{A\} \rightarrow \{B\}$ between consecutive user activities:
        - **Support**: Frequency of transition occurrence across the entire population timeline:
        """)
        st.latex(r"\text{Support}(A \rightarrow B) = P(A \cap B)")
        st.markdown("""
        - **Confidence**: Conditional probability that gesture $B$ immediately follows gesture $A$:
        """)
        st.latex(r"\text{Confidence}(A \rightarrow B) = \frac{P(A \cap B)}{P(A)}")
        st.markdown("""
        - **Lift**: Degree of dependency between activities beyond random baseline chance:
        """)
        st.latex(r"\text{Lift}(A \rightarrow B) = \frac{\text{Confidence}(A \rightarrow B)}{P(B)}")

# ------------------------------------------------------------------------------
# TAB 6: GLOBAL INTELLIGENCE
# ------------------------------------------------------------------------------
with tab_global:
    st.header("GLOBAL SYSTEM INTELLIGENCE")
    
    sub_summaries = global_stats.get('subjectSummaries', [])
    avg_conf_all = (sum(s['avgConf'] for s in sub_summaries) / len(sub_summaries) * 100) if sub_summaries else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown("<div class='card' style='border-left: 4px solid #7ee787;'><div class='stat-label'>Ensemble Test Accuracy</div><div class='stat-val' style='color:#7ee787'>73.0%</div><div class='stat-label'>Unseen Test Subjects</div></div>", unsafe_allow_html=True)
    m2.markdown("<div class='card'><div class='stat-label'>Inference Latency</div><div class='stat-val'>&lt;1.2ms</div><div class='stat-label'>Fast CPU Inference</div></div>", unsafe_allow_html=True)
    m3.markdown(f"<div class='card'><div class='stat-label'>Analyzed Windows</div><div class='stat-val' style='color:#00f2fe'>{global_stats.get('totalFrames', 34326):,}</div><div class='stat-label'>Across {global_stats.get('totalSubjects', 51)} Subjects</div></div>", unsafe_allow_html=True)
    m4.markdown(f"<div class='card' style='border-left: 4px solid #f0883e;'><div class='stat-label'>Macro Specificity</div><div class='stat-val' style='color:#f0883e'>98.4%</div><div class='stat-label'>Low False Alarm Rate</div></div>", unsafe_allow_html=True)

    g1, g2 = st.columns(2)
    if os.path.exists("data/outputs/class_distribution.png"):
        with g1: st.image("data/outputs/class_distribution.png", caption="Industrial Dataset Distribution (3.44 Million Records)")
    if os.path.exists("data/outputs/model_comparison.png"):
        with g2: st.image("data/outputs/model_comparison.png", caption="Machine Learning Algorithm Comparison")

    st.divider()
    st.subheader("GLOBAL SENSOR ATTRIBUTION")
    sensor_names_g = ['AccX', 'AccY', 'AccZ', 'AccRes', 'GyroX', 'GyroY', 'GyroZ', 'GyroRes']
    global_attr = global_stats.get('avgSensorImp', [0.0]*8)
    fig_attr = go.Figure(go.Bar(x=sensor_names_g, y=global_attr, marker_color=['#58a6ff','#58a6ff','#58a6ff','#7ee787','#f0883e','#f0883e','#f0883e','#00f2fe']))
    fig_attr.update_layout(template='plotly_dark', height=350, title='Global Mean Sensor Channel Importance', yaxis_title='Normalized Attribution', margin=dict(l=40,r=20,t=50,b=40))
    st.plotly_chart(fig_attr, use_container_width=True)
