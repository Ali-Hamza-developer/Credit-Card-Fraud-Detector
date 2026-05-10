# ============================================================
#   Credit Card Fraud Detection — ML Dashboard
#   Built by Ali Hamza | CS Portfolio Project
# ============================================================

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
)
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import streamlit as st

# ── Page Config ────────────────
st.set_page_config(
    page_title="Fraud Detector",
    page_icon="🛡️",
    layout="wide",
)

# ── Custom CSS — clean dark theme, no background image ──
st.markdown(
    """
    <style>
        /* Global */
        html, body, [class*="css"] {
            font-family: 'Segoe UI', sans-serif;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }

        /* Header banner */
        .header-banner {
            background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
            border-radius: 14px;
            padding: 2rem 2.5rem;
            margin-bottom: 1.8rem;
            color: white;
        }
        .header-banner h1 {
            font-size: 2.2rem;
            font-weight: 700;
            margin: 0;
            letter-spacing: -0.5px;
        }
        .header-banner p {
            font-size: 0.95rem;
            color: #a0bfd0;
            margin: 0.4rem 0 0;
        }

        /* Metric cards */
        .metric-row {
            display: flex;
            gap: 1rem;
            margin-bottom: 1.5rem;
            flex-wrap: wrap;
        }
        .metric-card {
            flex: 1;
            min-width: 160px;
            background: #1e2d3d;
            border: 1px solid #2e4057;
            border-radius: 12px;
            padding: 1.2rem 1.5rem;
            color: white;
        }
        .metric-card .label {
            font-size: 0.75rem;
            color: #7fa8c0;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        .metric-card .value {
            font-size: 1.8rem;
            font-weight: 700;
            margin-top: 0.3rem;
        }
        .metric-card .value.green  { color: #4ade80; }
        .metric-card .value.blue   { color: #60a5fa; }
        .metric-card .value.yellow { color: #fbbf24; }
        .metric-card .value.red    { color: #f87171; }

        /* Section titles */
        .section-title {
            font-size: 1.1rem;
            font-weight: 600;
            color: #cbd5e1;
            border-left: 4px solid #3b82f6;
            padding-left: 0.7rem;
            margin: 1.5rem 0 1rem;
        }

        /* Footer */
        .footer {
            text-align: center;
            color: #4a6580;
            font-size: 0.8rem;
            margin-top: 3rem;
            padding-top: 1rem;
            border-top: 1px solid #1e2d3d;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Header ─────────────
st.markdown(
    """
    <div class="header-banner">
        <h1>🛡️ Credit Card Fraud Detector</h1>
        <p>Apply supervised ML algorithms on real fraud data · Built by <strong>Ali Hamza</strong></p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Load Data ─────────────
@st.cache_data
def load_data():
    data = pd.read_csv("Updated_Credit_card.csv")
    return data

data = load_data()
X, Y = data.drop(["Class"], axis=1), data["Class"]

# ── Sidebar ──────────────
st.sidebar.markdown("## ⚙️ Configuration")
test_size = st.sidebar.slider("Test Split Size (%)", 10, 40, 20) / 100

algorithm = st.sidebar.selectbox(
    "ML Algorithm",
    ("KNN", "SVM", "Decision Tree", "Naive Bayes", "Random Forest", "Logistic Regression"),
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Algorithm Parameters")


def add_parameters(algorithm):
    params = {}
    if algorithm == "SVM":
        params["C"] = st.sidebar.slider("C (Regularization)", 0.01, 10.0, 1.0)
        params["kernel"] = st.sidebar.selectbox("Kernel", ("rbf", "linear", "poly", "sigmoid"))
    elif algorithm == "KNN":
        params["K"] = st.sidebar.slider("Neighbors (K)", 1, 20, 5)
        params["weights"] = st.sidebar.selectbox("Weights", ("uniform", "distance"))
    elif algorithm == "Naive Bayes":
        st.sidebar.info("No hyperparameters for Naive Bayes.")
    elif algorithm == "Decision Tree":
        params["max_depth"] = st.sidebar.slider("Max Depth", 2, 20, 5)
        params["criterion"] = st.sidebar.selectbox("Criterion", ("gini", "entropy"))
        params["splitter"] = st.sidebar.selectbox("Splitter", ("best", "random"))
        params["random_state"] = 42
    elif algorithm == "Random Forest":
        params["max_depth"] = st.sidebar.slider("Max Depth", 2, 20, 5)
        params["n_estimators"] = st.sidebar.slider("Estimators", 1, 50, 10)
        params["criterion"] = st.sidebar.selectbox("Criterion", ("gini", "entropy"))
        params["random_state"] = 42
    else:  # Logistic Regression
        params["C"] = st.sidebar.slider("C (Regularization)", 0.01, 10.0, 1.0)
        params["penalty"] = st.sidebar.selectbox("Penalty", ("l2", None))
        params["fit_intercept"] = st.sidebar.checkbox("Fit Intercept", True)
        params["n_jobs"] = -1
    return params


def build_model(algorithm, params):
    if algorithm == "KNN":
        return KNeighborsClassifier(n_neighbors=params["K"], weights=params["weights"])
    elif algorithm == "SVM":
        return SVC(C=params["C"], kernel=params["kernel"], probability=True)
    elif algorithm == "Decision Tree":
        return DecisionTreeClassifier(**{k: v for k, v in params.items()})
    elif algorithm == "Naive Bayes":
        return GaussianNB()
    elif algorithm == "Random Forest":
        return RandomForestClassifier(**{k: v for k, v in params.items()})
    else:
        return LogisticRegression(
            C=params.get("C", 1.0),
            penalty=params.get("penalty", "l2"),
            fit_intercept=params.get("fit_intercept", True),
            n_jobs=-1,
            max_iter=1000,
        )


params = add_parameters(algorithm)

# ── Train / Test Split ───────────────
x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=test_size, random_state=42)
x_train = np.ascontiguousarray(x_train)
y_train = np.ascontiguousarray(y_train)
x_test  = np.ascontiguousarray(x_test)
y_test  = np.ascontiguousarray(y_test)

model = build_model(algorithm, params)
model.fit(x_train, y_train)
predict = model.predict(x_test)

train_acc = model.score(x_train, y_train) * 100
test_acc  = accuracy_score(y_test, predict) * 100
fraud_count     = int((predict == 1).sum())
non_fraud_count = int((predict == 0).sum())

# ── Metric Cards ─────────────────────
st.markdown(
    f"""
    <div class="metric-row">
        <div class="metric-card">
            <div class="label">Training Accuracy</div>
            <div class="value blue">{train_acc:.1f}%</div>
        </div>
        <div class="metric-card">
            <div class="label">Testing Accuracy</div>
            <div class="value green">{test_acc:.1f}%</div>
        </div>
        <div class="metric-card">
            <div class="label">Fraud Detected</div>
            <div class="value red">{fraud_count}</div>
        </div>
        <div class="metric-card">
            <div class="label">Legitimate Txns</div>
            <div class="value yellow">{non_fraud_count}</div>
        </div>
        <div class="metric-card">
            <div class="label">Total Records</div>
            <div class="value blue">{len(predict)}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Dataset Info ───────────
st.markdown('<div class="section-title">📋 Dataset Overview</div>', unsafe_allow_html=True)
col1, col2 = st.columns(2)
with col1:
    st.write(f"**Algorithm:** {algorithm}")
    st.write(f"**Features:** {X.shape[1]}")
    st.write(f"**Total Samples:** {X.shape[0]:,}")
with col2:
    st.write(f"**Training Samples:** {x_train.shape[0]:,}")
    st.write(f"**Testing Samples:** {x_test.shape[0]:,}")
    st.write(f"**Classes:** Not Fraud (0) · Fraud (1)")

with st.expander("🔍 Preview Raw Data"):
    st.dataframe(data.head(20), use_container_width=True)

# ── Classification Report ─────────────────────────────────────
st.markdown('<div class="section-title">📊 Classification Report</div>', unsafe_allow_html=True)
report = classification_report(y_test, predict, target_names=["Not Fraud", "Fraud"], output_dict=True)
report_df = pd.DataFrame(report).transpose().round(3)
st.dataframe(report_df, use_container_width=True)

# ── Charts ──────────────────
st.markdown('<div class="section-title">📈 Visual Analysis</div>', unsafe_allow_html=True)

dark_bg  = "#0e1621"
card_bg  = "#1e2d3d"
accent1  = "#3b82f6"
accent2  = "#f87171"
text_col = "#cbd5e1"

plt.rcParams.update({
    "figure.facecolor":  dark_bg,
    "axes.facecolor":    card_bg,
    "axes.edgecolor":    "#2e4057",
    "axes.labelcolor":   text_col,
    "xtick.color":       text_col,
    "ytick.color":       text_col,
    "text.color":        text_col,
    "grid.color":        "#2e4057",
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
})

tab1, tab2, tab3, tab4 = st.tabs(["🔵 PCA Scatter", "🟥 Confusion Matrix", "📉 ROC Curve", "🥧 Class Distribution"])

# Tab 1 — PCA Scatter
with tab1:
    pca = PCA(3)
    x_pca = pca.fit_transform(x_test)
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = [accent1 if p == 0 else accent2 for p in predict]
    ax.scatter(x_pca[:, 0], x_pca[:, 1], c=colors, alpha=0.45, s=14, edgecolors="none")
    patch_legit = mpatches.Patch(color=accent1, label="Not Fraud")
    patch_fraud = mpatches.Patch(color=accent2, label="Fraud")
    ax.legend(handles=[patch_legit, patch_fraud], facecolor=card_bg)
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.set_title("PCA — Transaction Scatter", fontweight="bold")
    ax.grid(True)
    st.pyplot(fig)

# Tab 2 — Confusion Matrix
with tab2:
    cm = confusion_matrix(y_test, predict)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Not Fraud", "Fraud"],
        yticklabels=["Not Fraud", "Fraud"],
        ax=ax,
        linewidths=0.5,
        linecolor="#2e4057",
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix", fontweight="bold")
    st.pyplot(fig)

# Tab 3 — ROC Curve (only if model supports probability)
with tab3:
    try:
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(x_test)[:, 1]
        else:
            y_prob = model.decision_function(x_test)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(fpr, tpr, color=accent1, lw=2, label=f"ROC Curve (AUC = {roc_auc:.3f})")
        ax.plot([0, 1], [0, 1], color="#4a6580", linestyle="--", lw=1)
        ax.fill_between(fpr, tpr, alpha=0.08, color=accent1)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve", fontweight="bold")
        ax.legend(facecolor=card_bg)
        ax.grid(True)
        st.pyplot(fig)
    except Exception:
        st.info("ROC Curve not available for this algorithm configuration.")

# Tab 4 — Class Distribution
with tab4:
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    # Actual distribution
    actual_counts = pd.Series(y_test).value_counts()
    axes[0].bar(
        ["Not Fraud", "Fraud"],
        [actual_counts.get(0, 0), actual_counts.get(1, 0)],
        color=[accent1, accent2],
        width=0.5,
        edgecolor="none",
    )
    axes[0].set_title("Actual Distribution", fontweight="bold")
    axes[0].set_ylabel("Count")
    axes[0].grid(axis="y")

    # Predicted distribution
    pred_series = pd.Series(predict)
    pred_counts = pred_series.value_counts()
    axes[1].bar(
        ["Not Fraud", "Fraud"],
        [pred_counts.get(0, 0), pred_counts.get(1, 0)],
        color=[accent1, accent2],
        width=0.5,
        edgecolor="none",
    )
    axes[1].set_title("Predicted Distribution", fontweight="bold")
    axes[1].set_ylabel("Count")
    axes[1].grid(axis="y")

    fig.tight_layout()
    st.pyplot(fig)

# ── Footer ──────────────────────
st.markdown(
    """
    <div class="footer">
        🛡️  Credit Card Fraud Detector &nbsp;|&nbsp;
        Built by <strong>Ali Hamza</strong> &nbsp;
        
    </div>
    """,
    unsafe_allow_html=True,
)