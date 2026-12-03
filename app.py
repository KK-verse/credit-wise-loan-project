from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from loan_app.modeling import INPUT_COLUMNS, MODEL_ORDER, build_model_bundle, predict_applicant


APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / "data" / "loan_approval_data.csv"
if not DATA_PATH.exists():
    DATA_PATH = APP_DIR / "loan_approval_data.csv"
NAV_ITEMS = ["Overview", "Loan application", "Model performance", "About project"]

st.set_page_config(
    page_title="CreditWise | Loan approval lab",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    :root { --navy:#10243b; --navy-2:#173959; --blue:#2563eb; --teal:#18a6a0; --ink:#17263b; --muted:#718096; --line:#e5eaf0; --canvas:#f5f7fa; }
    html, body, [class*="css"] { font-family:'DM Sans', sans-serif; color:var(--ink); }
    .stApp { background:var(--canvas); }
    [data-testid="stSidebar"] { background:linear-gradient(180deg,#10243b 0%,#173959 100%); }
    [data-testid="stSidebar"] * { color:#eef4fb !important; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label { padding:0.5rem 0.65rem; border-radius:0.65rem; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:#ffffff18; }
    .block-container { padding-top:2rem; padding-bottom:3rem; max-width:1440px; }
    h1,h2,h3 { font-family:'Manrope',sans-serif; letter-spacing:-0.035em; color:var(--navy); }
    h1 { font-weight:800; }
    .eyebrow { text-transform:uppercase; letter-spacing:.13em; font-size:.72rem; font-weight:700; color:#9bb7d1; }
    .hero { border-radius:1.4rem; padding:2.1rem 2.2rem; color:white; background:linear-gradient(115deg,#10243b 0%,#173959 62%,#1b6877 100%); box-shadow:0 18px 42px #10243b20; }
    .hero h1 { color:white; margin:.3rem 0 .55rem; font-size:2.35rem; }
    .hero p { color:#d9e5f0; max-width:760px; margin:0; font-size:1rem; line-height:1.7; }
    .hero-chip { display:inline-block; margin-top:1.25rem; border:1px solid #ffffff38; color:#edf5fc; background:#ffffff12; padding:.42rem .75rem; border-radius:2rem; font-size:.78rem; }
    .metric-card { background:white; border:1px solid var(--line); border-radius:1rem; padding:1rem 1.1rem; box-shadow:0 6px 18px #10243b08; min-height:104px; }
    .metric-label { color:var(--muted); font-size:.78rem; font-weight:600; }
    .metric-value { color:var(--navy); font-family:'Manrope',sans-serif; font-size:1.65rem; font-weight:800; margin-top:.2rem; }
    .metric-note { color:#8492a6; font-size:.72rem; margin-top:.12rem; }
    .panel { background:white; border:1px solid var(--line); border-radius:1rem; padding:1.2rem 1.35rem; box-shadow:0 6px 18px #10243b08; }
    .panel-title { color:var(--navy); font-family:'Manrope',sans-serif; font-weight:800; font-size:1.08rem; margin-bottom:.25rem; }
    .panel-copy { color:var(--muted); font-size:.88rem; line-height:1.6; }
    .notice { border-radius:.85rem; padding:.9rem 1rem; background:#eef5ff; border:1px solid #d9e9ff; color:#284463; font-size:.86rem; line-height:1.6; }
    .result-approved { background:linear-gradient(125deg,#e7f8f4,#f8fffd); border:1px solid #bfe8dc; border-radius:1.2rem; padding:1.5rem; }
    .result-rejected { background:linear-gradient(125deg,#fff0ee,#fffaf9); border:1px solid #f4d2cd; border-radius:1.2rem; padding:1.5rem; }
    .result-title { font-family:'Manrope',sans-serif; font-size:1.65rem; font-weight:800; margin:.1rem 0 .35rem; }
    .result-sub { color:#526275; line-height:1.55; }
    div.stButton > button[kind="primary"] { background:linear-gradient(100deg,#2563eb,#1a8eaa); border:0; border-radius:.72rem; min-height:2.8rem; font-weight:700; }
    div.stButton > button[kind="primary"]:hover { border:0; filter:brightness(1.05); }
    [data-testid="stMetric"] { background:white; border:1px solid var(--line); border-radius:.85rem; padding:.85rem 1rem; }
    div[data-testid="stForm"] { border:1px solid var(--line); border-radius:1rem; padding:1rem 1.2rem; background:white; }
    [data-testid="stDataFrame"] { border-radius:.8rem; }
    footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Recreating the notebook models and holdout evaluation…")
def load_bundle(path: str) -> dict[str, Any]:
    return build_model_bundle(path)


def metric_card(label: str, value: str, note: str = "") -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def panel_heading(title: str, copy: str | None = None) -> None:
    st.markdown(f'<div class="panel-title">{title}</div>', unsafe_allow_html=True)
    if copy:
        st.markdown(f'<div class="panel-copy">{copy}</div>', unsafe_allow_html=True)


def make_prediction_form(bundle: dict[str, Any]) -> dict[str, Any] | None:
    defaults = bundle["defaults"]
    choices = bundle["categories"]
    with st.form("loan_application_form", clear_on_submit=False):
        st.markdown("#### Applicant profile")
        left, right = st.columns(2)
        values: dict[str, Any] = {}
        with left:
            values["Applicant_Income"] = st.number_input(
                "Applicant income (dataset units)", min_value=0.0, value=float(defaults["Applicant_Income"]), step=500.0, format="%.2f"
            )
            values["Coapplicant_Income"] = st.number_input(
                "Co-applicant income (dataset units)", min_value=0.0, value=float(defaults["Coapplicant_Income"]), step=500.0, format="%.2f"
            )
            values["Employment_Status"] = st.selectbox("Employment status", choices["Employment_Status"])
            values["Age"] = st.number_input("Age", min_value=18, max_value=100, value=int(round(defaults["Age"])), step=1)
            values["Marital_Status"] = st.selectbox("Marital status", choices["Marital_Status"])
            values["Dependents"] = st.number_input("Dependents", min_value=0, max_value=20, value=int(round(defaults["Dependents"])), step=1)
            values["Credit_Score"] = st.number_input("Credit score", min_value=300, max_value=850, value=int(round(defaults["Credit_Score"])), step=1)
            values["Existing_Loans"] = st.number_input("Existing loans", min_value=0, max_value=50, value=int(round(defaults["Existing_Loans"])), step=1)
            values["DTI_Ratio"] = st.number_input("Debt-to-income ratio (0–1)", min_value=0.0, max_value=1.0, value=float(defaults["DTI_Ratio"]), step=0.01, format="%.2f")
        with right:
            values["Savings"] = st.number_input(
                "Savings (dataset units)", min_value=0.0, value=float(defaults["Savings"]), step=500.0, format="%.2f"
            )
            values["Collateral_Value"] = st.number_input(
                "Collateral value (dataset units)", min_value=0.0, value=float(defaults["Collateral_Value"]), step=500.0, format="%.2f"
            )
            values["Loan_Amount"] = st.number_input(
                "Requested loan amount (dataset units)", min_value=0.0, value=float(defaults["Loan_Amount"]), step=500.0, format="%.2f"
            )
            values["Loan_Term"] = st.number_input("Loan term (months)", min_value=1, max_value=600, value=int(round(defaults["Loan_Term"])), step=1)
            values["Loan_Purpose"] = st.selectbox("Loan purpose", choices["Loan_Purpose"])
            values["Property_Area"] = st.selectbox("Property area", choices["Property_Area"])
            values["Education_Level"] = st.selectbox("Education level", choices["Education_Level"])
            values["Gender"] = st.selectbox("Gender", choices["Gender"])
            values["Employer_Category"] = st.selectbox("Employer category", choices["Employer_Category"])
        st.markdown("#### Prediction settings")
        model_name = st.selectbox("Model", MODEL_ORDER, index=2)
        submitted = st.form_submit_button("Predict loan outcome", type="primary", use_container_width=True)
    if submitted:
        missing = [column for column in INPUT_COLUMNS if column not in values]
        if missing:
            st.error("Some required applicant fields are missing. Please complete the form and try again.")
            return None
        if any(not np.isfinite(float(values[column])) for column in (
            "Applicant_Income", "Coapplicant_Income", "Age", "Dependents", "Credit_Score",
            "Existing_Loans", "DTI_Ratio", "Savings", "Collateral_Value", "Loan_Amount", "Loan_Term"
        )):
            st.error("Enter valid finite numbers in each numeric field.")
            return None
        result = predict_applicant(bundle, values, model_name)
        st.session_state["last_prediction"] = {"values": values, **result}
        return st.session_state["last_prediction"]
    return st.session_state.get("last_prediction")


def show_overview(bundle: dict[str, Any]) -> None:
    raw = bundle["raw_dataset"]
    observed_targets = raw["Loan_Approved"].dropna().astype(str).value_counts()
    labeled_rows = int(observed_targets.sum())
    approvals = int(observed_targets.get("Yes", 0))
    approval_rate = approvals / labeled_rows if labeled_rows else 0.0
    incomplete_rows = int(raw.isna().any(axis=1).sum())

    st.markdown(
        '<div class="hero"><div class="eyebrow">CreditWise · decision support lab</div>'
        '<h1>Make the next lending decision clearer.</h1>'
        '<p>Explore a supervised loan approval project built from applicant, credit, income, and loan details. Run a transparent model prediction, inspect how three classifiers compare, and review the workflow behind the result.</p>'
        '<span class="hero-chip">KNN &nbsp;·&nbsp; Logistic Regression &nbsp;·&nbsp; Gaussian Naive Bayes</span></div>',
        unsafe_allow_html=True,
    )
    st.write("")
    cols = st.columns(4)
    with cols[0]: metric_card("DATASET RECORDS", f"{len(raw):,}", "Rows in the supplied CSV")
    with cols[1]: metric_card("MODEL INPUTS", "18", "Applicant and loan fields")
    with cols[2]: metric_card("OBSERVED APPROVALS", f"{approval_rate:.1%}", f"{approvals} of {labeled_rows} labeled rows")
    with cols[3]: metric_card("ROWS WITH MISSING DATA", f"{incomplete_rows:,}", "One or more fields are missing")

    st.write("")
    chart_col, insight_col = st.columns([1.05, 0.95], gap="large")
    with chart_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        panel_heading("Approval labels in the source", "Counts exclude rows where the approval label is blank.")
        target_data = pd.DataFrame({"Outcome": observed_targets.index, "Applicants": observed_targets.values})
        fig = px.pie(
            target_data,
            names="Outcome",
            values="Applicants",
            hole=0.66,
            color="Outcome",
            color_discrete_map={"Yes": "#18a6a0", "No": "#173959"},
        )
        fig.update_traces(textposition="inside", textinfo="percent+label", marker_line_color="white", marker_line_width=3)
        fig.update_layout(height=330, margin=dict(l=5, r=5, t=15, b=5), showlegend=False, paper_bgcolor="rgba(0,0,0,0)", font_color="#17263b")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)
    with insight_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        panel_heading("A quick read of the project", "The app rebuilds the notebook estimators from the supplied CSV when its model cache is empty.")
        top_metrics = sorted(bundle["evaluation"].items(), key=lambda item: item[1]["accuracy"], reverse=True)
        best_name, best = top_metrics[0]
        st.markdown(
            f"<div style='font-size:2rem;font-weight:800;color:#10243b;margin:.75rem 0 .2rem'>{best['accuracy']:.1%}</div>"
            f"<div class='panel-copy'>Highest holdout accuracy: <b>{best_name}</b> · 200 test rows</div>",
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="notice"><b>How to read a result</b><br>The output is a machine-learning estimate from this project dataset. It is not a bank decision, loan offer, or credit recommendation. Model probabilities are not calibrated.</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    st.write("")
    alg_cols = st.columns(3)
    for col, (name, detail) in zip(alg_cols, [
        ("K-Nearest Neighbors", "Compares a new applicant with nearby examples in scaled feature space."),
        ("Logistic Regression", "Estimates a linear decision boundary for the binary approval label."),
        ("Gaussian Naive Bayes", "Uses class-conditional feature distributions to estimate each outcome."),
    ]):
        with col:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            panel_heading(name, detail)
            st.markdown('</div>', unsafe_allow_html=True)


def show_application(bundle: dict[str, Any]) -> None:
    st.title("Loan application")
    st.caption("Enter the applicant attributes used by the original model. Applicant ID was excluded during training.")
    st.markdown('<div class="notice">All fields are required for this form. The prediction uses the original dataset imputation, encoding, and scaling steps before scoring.</div>', unsafe_allow_html=True)
    st.write("")
    result = make_prediction_form(bundle)
    if result:
        st.write("")
        approved = result["approved"]
        klass = "result-approved" if approved else "result-rejected"
        label = "Loan approved" if approved else "Loan rejected"
        glyph = "✓" if approved else "×"
        st.markdown(
            f'<div class="{klass}"><div style="font-size:1.45rem;font-weight:800">{glyph}</div>'
            f'<div class="result-title">{label}</div>'
            f'<div class="result-sub">Predicted by <b>{result["model_name"]}</b> using this project’s recreated notebook model.</div></div>',
            unsafe_allow_html=True,
        )
        st.write("")
        p1, p2, p3 = st.columns(3)
        with p1: st.metric("Estimated approval probability", f"{result['approval_probability']:.1%}")
        with p2: st.metric("Estimated rejection probability", f"{1 - result['approval_probability']:.1%}")
        with p3: st.metric("Selected model", result["model_name"])
        st.markdown('<div class="notice">This is an ML prediction for demonstration and learning. It is not an actual bank decision. Probabilities are model scores and have not been calibrated.</div>', unsafe_allow_html=True)


def show_performance(bundle: dict[str, Any]) -> None:
    st.title("Model performance")
    st.caption("All values are computed from the notebook’s deterministic 80/20 holdout split (random_state=42).")
    evaluation = bundle["evaluation"]
    metrics_rows = []
    for name in MODEL_ORDER:
        values = evaluation[name]
        metrics_rows.append({
            "Model": name,
            "Accuracy": values["accuracy"],
            "Precision": values["precision"],
            "Recall": values["recall"],
            "F1-score": values["f1"],
            "ROC AUC": values["auc"],
        })
    metrics = pd.DataFrame(metrics_rows)
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    panel_heading("Holdout scorecard", "Scores are recomputed from the exact split and model settings in loan.ipynb.")
    st.dataframe(
        metrics.style.format({column: "{:.3f}" for column in metrics.columns if column != "Model"}),
        hide_index=True,
        use_container_width=True,
    )
    st.markdown('</div>', unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        panel_heading("Metric comparison", "Interactive comparison across classifiers.")
        fig = px.bar(
            metrics.melt(id_vars="Model", var_name="Metric", value_name="Score"),
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            color_discrete_map={"KNN": "#18a6a0", "Logistic Regression": "#2563eb", "Naive Bayes": "#173959"},
            hover_data={"Score": ":.4f"},
        )
        fig.update_layout(height=390, margin=dict(l=5, r=5, t=15, b=5), yaxis=dict(range=[0, 1]), legend_title_text="", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        panel_heading("ROC curves", "AUC is calculated from each model’s probability scores on the same holdout rows.")
        roc_fig = go.Figure()
        colors = {"KNN": "#18a6a0", "Logistic Regression": "#2563eb", "Naive Bayes": "#173959"}
        for name in MODEL_ORDER:
            values = evaluation[name]
            roc_fig.add_trace(go.Scatter(
                x=values["fpr"], y=values["tpr"], mode="lines",
                name=f"{name} · AUC {values['auc']:.3f}", line=dict(width=3, color=colors[name]),
            ))
        roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line=dict(color="#aab5c2", dash="dash")))
        roc_fig.update_layout(height=390, margin=dict(l=5, r=5, t=15, b=5), xaxis_title="False positive rate", yaxis_title="True positive rate", xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]), paper_bgcolor="rgba(0,0,0,0)", legend_title_text="")
        st.plotly_chart(roc_fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.write("")
    st.markdown("### Confusion matrices")
    st.caption("Rows are actual labels (No, Yes); columns are predicted labels (No, Yes).")
    tabs = st.tabs(MODEL_ORDER)
    for tab, name in zip(tabs, MODEL_ORDER):
        with tab:
            matrix = evaluation[name]["confusion_matrix"]
            fig = px.imshow(
                matrix,
                text_auto=True,
                x=["Predicted No", "Predicted Yes"],
                y=["Actual No", "Actual Yes"],
                color_continuous_scale=[[0, "#eaf1f8"], [1, "#173959"]],
                aspect="auto",
                labels=dict(x="Prediction", y="Actual", color="Applicants"),
            )
            fig.update_layout(height=315, margin=dict(l=5, r=5, t=10, b=5), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)


def show_about(bundle: dict[str, Any]) -> None:
    st.title("About the project")
    st.caption("A transparent view of the data, preprocessing, and evaluation choices in the original notebook.")
    raw = bundle["raw_dataset"]
    col_a, col_b, col_c = st.columns(3)
    with col_a: st.metric("Source rows", f"{len(raw):,}")
    with col_b: st.metric("Columns including target and ID", f"{len(raw.columns)}")
    with col_c: st.metric("Applicant features used", f"{len(INPUT_COLUMNS)}")

    st.markdown("### Problem statement")
    st.write("The project predicts the binary Loan_Approved outcome from applicant, income, credit, collateral, and requested-loan attributes. The prediction is a learning demonstration and should not be used to make real lending decisions.")
    st.markdown("### Dataset and EDA")
    observed = raw["Loan_Approved"].dropna().astype(str).value_counts()
    cols = st.columns(2)
    with cols[0]:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        missing_cells = int(raw.isna().sum().sum())
        records_with_missing = int(raw.isna().any(axis=1).sum())
        panel_heading("Source data quality", f"The active CSV has {missing_cells:,} missing cells; {records_with_missing:,} records have at least one missing field.")
        missing = pd.DataFrame({"Column": raw.columns, "Missing values": raw.isna().sum().values})
        missing = missing[missing["Missing values"] > 0].sort_values("Missing values", ascending=False)
        st.dataframe(missing, hide_index=True, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with cols[1]:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        panel_heading("Observed approval labels", f"{int(observed.get('Yes', 0))} Yes · {int(observed.get('No', 0))} No · {int(raw['Loan_Approved'].isna().sum())} missing")
        target_data = pd.DataFrame({"Outcome": observed.index, "Rows": observed.values})
        fig = px.bar(target_data, x="Outcome", y="Rows", color="Outcome", color_discrete_map={"Yes": "#18a6a0", "No": "#173959"}, text="Rows")
        fig.update_layout(height=270, margin=dict(l=5, r=5, t=10, b=5), showlegend=False, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("### Feature engineering and preprocessing")
    st.write("The notebook fills numeric columns with their mean and categorical columns with their most frequent value, LabelEncodes Education_Level, one-hot encodes the categories, splits 80/20 with random_state=42, and scales features with StandardScaler. The prediction path uses those same fitted transformations.")
    st.markdown('<div class="notice"><b>Important dataset caveat</b><br>The notebook’s categorical imputer also fills the 50 missing Loan_Approved values with the mode (“No”). That means its training/evaluation target contains labels not observed in the CSV. The displayed scores intentionally reproduce the notebook. Review the missing target rows before treating the scores as evidence of real-world performance.</div>', unsafe_allow_html=True)
    st.markdown("### Model evaluation")
    st.write("KNN uses 5 neighbors; Logistic Regression and Gaussian Naive Bayes use scikit-learn defaults. Accuracy, precision, recall, F1-score, confusion matrices, ROC curves, and AUC are calculated on the same held-out test rows. ROC/AUC were not recorded in the notebook; this dashboard calculates them from the recreated models’ test probabilities.")
    st.markdown('<div class="notice">The notebook creates DTI_Ratio_sq and Credit_Score_sq after it has already assigned the feature matrix used for the train/test split. The reported estimators do not use those two columns; this app follows the matrix actually used by the original model cells to keep the evaluation comparable.</div>', unsafe_allow_html=True)
    st.markdown("### ML workflow")
    st.write("CSV → missing-value imputation → label and one-hot encoding → holdout split → StandardScaler → KNN / Logistic Regression / Gaussian Naive Bayes → holdout evaluation → single-applicant prediction.")


def main() -> None:
    st.sidebar.markdown("<div style='padding:.35rem 0 1rem'><div style='font:800 1.35rem Manrope,sans-serif;letter-spacing:-.04em'>◈ CREDITWISE</div><div style='color:#bad0e4;font-size:.78rem'>Loan approval prediction</div></div>", unsafe_allow_html=True)
    page = st.sidebar.radio("Workspace", NAV_ITEMS, label_visibility="collapsed")
    st.sidebar.markdown("<div style='position:fixed;bottom:1.2rem;color:#b7c9dc;font-size:.72rem'>MODEL EXPLORATION · EDUCATIONAL USE</div>", unsafe_allow_html=True)

    if not DATA_PATH.exists():
        st.error(f"Dataset not found at {DATA_PATH}. Keep the supplied CSV in the data folder or beside app.py.")
        st.stop()
    try:
        bundle = load_bundle(str(DATA_PATH))
    except Exception as exc:
        st.error("The project data could not be prepared. Check that the CSV schema and requirements match the README.")
        st.exception(exc)
        st.stop()

    if page == "Overview":
        show_overview(bundle)
    elif page == "Loan application":
        show_application(bundle)
    elif page == "Model performance":
        show_performance(bundle)
    else:
        show_about(bundle)

    st.markdown("<div style='text-align:center;color:#8592a3;font-size:.75rem;padding:1.5rem 0 0'>CreditWise · Educational ML demonstration · Not a lending decision</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()


