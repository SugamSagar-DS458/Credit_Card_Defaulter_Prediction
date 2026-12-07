import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==========================================
# 1. PAGE CONFIG & CUSTOM CSS STYLING
# ==========================================
st.set_page_config(
    page_title="CreditGuard AI | Default Risk Engine",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Main container styling */
    .main {
        background-color: #0e1117;
    }
    /* Custom header banner */
    .hero-banner {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        padding: 1.8rem 2rem;
        border-radius: 14px;
        border: 1px solid #334155;
        margin-bottom: 1.5rem;
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #f8fafc;
        margin-bottom: 0.3rem;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #94a3b8;
        margin: 0;
    }
    /* Metric card styling */
    .kpi-card {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
    }
    .kpi-label {
        font-size: 0.85rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .kpi-value {
        font-size: 1.7rem;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 0.3rem;
    }
    /* Risk alert badges */
    .risk-badge-high {
        background-color: rgba(239, 68, 68, 0.15);
        color: #f87171;
        border: 1px solid #ef4444;
        padding: 0.8rem 1.2rem;
        border-radius: 10px;
        font-weight: 600;
        text-align: center;
        font-size: 1.1rem;
    }
    .risk-badge-low {
        background-color: rgba(34, 197, 94, 0.15);
        color: #4ade80;
        border: 1px solid #22c55e;
        padding: 0.8rem 1.2rem;
        border-radius: 10px;
        font-weight: 600;
        text-align: center;
        font-size: 1.1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# 2. LOAD MODEL BUNDLE & FEATURE ENGINEERING
# ==========================================
@st.cache_resource
def load_model_bundle(path: str = "credit_default_artifacts.pkl"):
    return joblib.load(path)


def clean_and_engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    df_clean = data.copy()

    if "ID" in df_clean.columns:
        df_clean = df_clean.drop(columns=["ID"])
    if "default.payment.next.month" in df_clean.columns:
        df_clean = df_clean.drop(columns=["default.payment.next.month"])
    if "PAY_0" in df_clean.columns:
        df_clean = df_clean.rename(columns={"PAY_0": "PAY_1"})

    df_clean["EDUCATION"] = df_clean["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df_clean["MARRIAGE"] = df_clean["MARRIAGE"].replace({0: 3})

    df_clean["UTILIZATION_RATIO_1"] = df_clean["BILL_AMT1"] / (df_clean["LIMIT_BAL"] + 1e-5)
    df_clean["PAY_TO_BILL_RATIO_1"] = np.where(
        df_clean["BILL_AMT1"] > 0,
        df_clean["PAY_AMT1"] / (df_clean["BILL_AMT1"] + 1e-5),
        1.0,
    )
    pay_cols = ["PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    df_clean["TOTAL_DELAY_MONTHS"] = (df_clean[pay_cols] > 0).sum(axis=1)

    bill_cols = ["BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]
    df_clean["AVG_BILL_AMT"] = df_clean[bill_cols].mean(axis=1)

    return df_clean


def prepare_model_features(data: pd.DataFrame) -> pd.DataFrame:
    model_input = data.copy()
    model_input = model_input.drop(
        columns=["ID", "default.payment.next.month"], errors="ignore"
    )
    if "PAY_1" in model_input.columns and "PAY_0" not in model_input.columns:
        model_input = model_input.rename(columns={"PAY_1": "PAY_0"})

    model_input["EDUCATION"] = model_input["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    model_input["MARRIAGE"] = model_input["MARRIAGE"].replace({0: 3})

    for column, (lower, upper) in outlier_bounds.items():
        model_input[column] = np.clip(model_input[column], lower, upper)
    if skewed_cols:
        model_input[skewed_cols] = power_transformer.transform(model_input[skewed_cols])

    encoded_input = pd.get_dummies(
        model_input, columns=["SEX", "EDUCATION", "MARRIAGE"], drop_first=True
    )
    encoded_input = encoded_input.reindex(columns=feature_cols, fill_value=0)
    scaled_input = scaler.transform(encoded_input)
    return pd.DataFrame(scaled_input, columns=feature_cols, index=data.index)


try:
    bundle = load_model_bundle()
    model = bundle["model"]
    model_name = bundle["model_name"]
    scaler = bundle["scaler"]
    power_transformer = bundle["power_transformer"]
    skewed_cols = bundle["skewed_cols"]
    outlier_bounds = bundle["outlier_bounds"]
    feature_cols = bundle["feature_columns"]
except FileNotFoundError:
    st.error(
        "Model file `'credit_default_artifacts.pkl'` not found in the current directory. "
        "Please run the training notebook first to generate the model artifact."
    )
    st.stop()

# ==========================================
# 3. HERO BANNER & SIDEBAR CONTROLS
# ==========================================
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-title">💳 CreditGuard AI — Default Risk Intelligence</div>
        <p class="hero-subtitle">
            Real-time credit card default probability scoring powered by {model_name} and its saved preprocessing pipeline
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("⚙️ Risk Engine Controls")
    strategy = st.radio(
        "Decision Threshold Strategy",
        options=["Standard (50%)", "Custom Threshold"],
        index=0,
    )

    if strategy == "Standard (50%)":
        active_threshold = 0.5
    else:
        active_threshold = st.slider("Custom Probability Cutoff", 0.05, 0.95, 0.5, 0.01)

    st.info(f"**Active Decision Cutoff:** `{active_threshold:.4f}`")
    st.markdown("---")
    st.markdown(
        """
        **Repayment Status Legend:**
        - `-2`: No consumption
        - `-1`: Paid in full
        - `0`: Revolving credit used
        - `1–8`: Payment delayed by *N* months
        """
    )

# ==========================================
# 4. MAIN TABS: SINGLE vs BATCH SCORING
# ==========================================
tab1, tab2 = st.tabs(["👤 Single Customer Risk Assessment", "📂 Batch CSV Scoring"])

with tab1:
    st.subheader("Customer Profile & 6-Month Financial History")

    # Quick Preset Buttons for Demoing
    col_preset1, col_preset2, _ = st.columns([1.2, 1.2, 3])
    if "preset" not in st.session_state:
        st.session_state.preset = "low"

    if col_preset1.button("🟢 Load Low-Risk Sample"):
        st.session_state.preset = "low"
    if col_preset2.button("🔴 Load High-Risk Sample"):
        st.session_state.preset = "high"

    is_high = st.session_state.preset == "high"

    with st.form("customer_form"):
        # Section A: Demographics & Credit Limit
        c1, c2, c3, c4, c5 = st.columns(5)
        limit_bal = c1.number_input("Credit Limit ($)", min_value=1000.0, max_value=1000000.0, value=30000.0 if is_high else 200000.0, step=5000.0)
        age = c2.number_input("Age", min_value=18, max_value=100, value=25 if is_high else 36)
        sex = c3.selectbox("Gender", options=[1, 2], format_func=lambda x: "Male" if x == 1 else "Female", index=0)
        education = c4.selectbox(
            "Education",
            options=[1, 2, 3, 4],
            format_func=lambda x: {1: "Graduate School", 2: "University", 3: "High School", 4: "Others"}[x],
            index=2 if is_high else 0,
        )
        marriage = c5.selectbox(
            "Marital Status",
            options=[1, 2, 3],
            format_func=lambda x: {1: "Married", 2: "Single", 3: "Others"}[x],
            index=1,
        )

        st.markdown("---")
        st.markdown("**Monthly Repayment Status (`PAY_1` = Most Recent → `PAY_6` = 6 Months Ago)**")
        p_cols = st.columns(6)
        default_pays = [2, 2, 2, 1, 0, 0] if is_high else [-1, -1, -1, -1, 0, -1]
        pay_statuses = []
        for idx, col in enumerate(p_cols):
            val = col.selectbox(
                f"Month -{idx+1}",
                options=[-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8],
                index=[-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8].index(default_pays[idx]),
                key=f"pay_{idx+1}",
            )
            pay_statuses.append(val)

        st.markdown("**Monthly Statement Bill Amounts ($)**")
        b_cols = st.columns(6)
        default_bills = [29500.0, 28900.0, 28100.0, 27500.0, 26000.0, 24000.0] if is_high else [12000.0, 15000.0, 11000.0, 9500.0, 14000.0, 10000.0]
        bill_amts = []
        for idx, col in enumerate(b_cols):
            val = col.number_input(
                f"Bill -{idx+1}",
                min_value=-50000.0,
                max_value=1000000.0,
                value=default_bills[idx],
                step=500.0,
                key=f"bill_{idx+1}",
            )
            bill_amts.append(val)

        st.markdown("**Monthly Previous Payment Amounts ($)**")
        pa_cols = st.columns(6)
        default_pay_amts = [0.0, 500.0, 0.0, 1000.0, 1000.0, 1200.0] if is_high else [12000.0, 15000.0, 11000.0, 9500.0, 14000.0, 10000.0]
        pay_amts = []
        for idx, col in enumerate(pa_cols):
            val = col.number_input(
                f"Paid -{idx+1}",
                min_value=0.0,
                max_value=1000000.0,
                value=default_pay_amts[idx],
                step=500.0,
                key=f"pay_amt_{idx+1}",
            )
            pay_amts.append(val)

        submitted = st.form_submit_button("🔍 Evaluate Default Risk", use_container_width=True, type="primary")

    if submitted:
        raw_input = pd.DataFrame(
            [
                {
                    "LIMIT_BAL": limit_bal,
                    "SEX": sex,
                    "EDUCATION": education,
                    "MARRIAGE": marriage,
                    "AGE": age,
                    "PAY_1": pay_statuses[0],
                    "PAY_2": pay_statuses[1],
                    "PAY_3": pay_statuses[2],
                    "PAY_4": pay_statuses[3],
                    "PAY_5": pay_statuses[4],
                    "PAY_6": pay_statuses[5],
                    "BILL_AMT1": bill_amts[0],
                    "BILL_AMT2": bill_amts[1],
                    "BILL_AMT3": bill_amts[2],
                    "BILL_AMT4": bill_amts[3],
                    "BILL_AMT5": bill_amts[4],
                    "BILL_AMT6": bill_amts[5],
                    "PAY_AMT1": pay_amts[0],
                    "PAY_AMT2": pay_amts[1],
                    "PAY_AMT3": pay_amts[2],
                    "PAY_AMT4": pay_amts[3],
                    "PAY_AMT5": pay_amts[4],
                    "PAY_AMT6": pay_amts[5],
                }
            ]
        )

        engineered_df = clean_and_engineer_features(raw_input)
        model_features = prepare_model_features(raw_input)
        prob_default = float(model.predict_proba(model_features)[:, 1][0])
        is_default = prob_default >= active_threshold

        st.markdown("### 📊 Risk Assessment Results")
        res_col1, res_col2 = st.columns([1.1, 1.3])

        with res_col1:
            # Plotly Gauge Chart
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=prob_default * 100,
                    number={"suffix": "%", "font": {"size": 40, "color": "#f8fafc"}},
                    delta={"reference": active_threshold * 100, "suffix": "% vs Cutoff"},
                    title={"text": "Default Probability", "font": {"size": 18, "color": "#cbd5e1"}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#94a3b8"},
                        "bar": {"color": "#ef4444" if is_default else "#22c55e"},
                        "bgcolor": "#1e293b",
                        "steps": [
                            {"range": [0, active_threshold * 100], "color": "rgba(34, 197, 94, 0.2)"},
                            {"range": [active_threshold * 100, 100], "color": "rgba(239, 68, 68, 0.2)"},
                        ],
                        "threshold": {
                            "line": {"color": "#facc15", "width": 4},
                            "thickness": 0.8,
                            "value": active_threshold * 100,
                        },
                    },
                )
            )
            fig_gauge.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font={"color": "#f8fafc"},
                height=300,
                margin=dict(l=20, r=20, t=50, b=20),
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

            if is_default:
                st.markdown(
                    f'<div class="risk-badge-high">⚠️ HIGH DEFAULT RISK — Flagged for Review (Prob: {prob_default:.1%})</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="risk-badge-low">✅ LOW DEFAULT RISK — Account in Good Standing (Prob: {prob_default:.1%})</div>',
                    unsafe_allow_html=True,
                )

        with res_col2:
            # Key Engineered Metrics Cards
            k1, k2, k3 = st.columns(3)
            util_ratio = engineered_df["UTILIZATION_RATIO_1"].iloc[0]
            pay_ratio = engineered_df["PAY_TO_BILL_RATIO_1"].iloc[0]
            delay_months = int(engineered_df["TOTAL_DELAY_MONTHS"].iloc[0])

            k1.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Credit Utilization</div><div class="kpi-value">{util_ratio:.1%}</div></div>',
                unsafe_allow_html=True,
            )
            k2.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Pay-to-Bill Ratio</div><div class="kpi-value">{pay_ratio:.1%}</div></div>',
                unsafe_allow_html=True,
            )
            k3.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Delayed Months (6M)</div><div class="kpi-value">{delay_months} / 6</div></div>',
                unsafe_allow_html=True,
            )

            # 6-Month Bill vs Payment Trend Chart
            months_labels = ["Month -6", "Month -5", "Month -4", "Month -3", "Month -2", "Month -1 (Recent)"]
            trend_df = pd.DataFrame(
                {
                    "Month": months_labels,
                    "Statement Bill ($)": bill_amts[::-1],
                    "Payment Made ($)": pay_amts[::-1],
                }
            )
            fig_trend = px.line(
                trend_df,
                x="Month",
                y=["Statement Bill ($)", "Payment Made ($)"],
                markers=True,
                title="6-Month Billing vs. Repayment Trajectory",
                color_discrete_map={"Statement Bill ($)": "#f97316", "Payment Made ($)": "#38bdf8"},
            )
            fig_trend.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(30, 41, 59, 0.5)",
                font={"color": "#e2e8f0"},
                height=260,
                margin=dict(l=10, r=10, t=40, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_trend, use_container_width=True)

with tab2:
    st.subheader("Batch Portfolio Scoring")
    st.write("Upload a CSV file containing customer records (with the same columns as `Credit_Card_Default.csv`) to score all accounts at once.")

    uploaded_file = st.file_uploader("Upload Customer CSV", type=["csv"])
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.write(f"Loaded **{len(batch_df):,}** customer records.")

        try:
            X_batch = prepare_model_features(batch_df)
            batch_probs = model.predict_proba(X_batch)[:, 1]
            batch_preds = (batch_probs >= active_threshold).astype(int)

            results_df = batch_df.copy()
            results_df["Default_Probability"] = np.round(batch_probs, 4)
            results_df["Predicted_Default"] = batch_preds
            results_df["Risk_Tier"] = np.where(
                batch_probs >= active_threshold,
                "High Risk",
                np.where(batch_probs >= active_threshold * 0.6, "Moderate Risk", "Low Risk"),
            )

            # Summary KPIs
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Accounts Scored", f"{len(results_df):,}")
            m2.metric("Flagged High-Risk Accounts", f"{batch_preds.sum():,}", f"{batch_preds.mean():.1%} of portfolio")
            m3.metric("Average Portfolio Default Prob", f"{batch_probs.mean():.2%}")

            st.dataframe(results_df.head(50), use_container_width=True)

            csv_out = results_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Full Scored Portfolio CSV",
                data=csv_out,
                file_name="scored_credit_portfolio.csv",
                mime="text/csv",
                type="primary",
            )
        except KeyError as e:
            st.error(f"Missing required column in uploaded CSV: {e}")