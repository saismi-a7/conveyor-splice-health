
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

# -----------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="Conveyor AI | Splice Health",
    page_icon="🏭",
    layout="wide"
)

# -----------------------------------------
# LOAD MODELS AND DATA
# -----------------------------------------

@st.cache_resource
def load_models():
    classifier = joblib.load("conveyor_splice_model.pkl")
    forecaster = joblib.load(
        "conveyor_splice_forecast_model.pkl"
    )
    return classifier, forecaster

@st.cache_data
def load_data():
    return pd.read_csv("conveyor_time_series_dataset.csv")

try:
    model, forecast_model = load_models()
    data = load_data()
except Exception as e:
    st.error(f"Could not load project files: {e}")
    st.stop()

sensor_columns = list(model.feature_names_in_)
lag_features = list(forecast_model.feature_names_in_)

required = (
    sensor_columns
    + ["joint_id", "cycle", "critical_risk"]
)

missing = [c for c in required if c not in data.columns]

if missing:
    st.error(f"Missing dataset columns: {missing}")
    st.stop()

# -----------------------------------------
# WEBSITE HEADER
# -----------------------------------------

st.markdown("""
<style>
.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #1597C9;
}
.subtitle {
    color: #9CA3AF;
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="main-title">🏭 CONVEYOR AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Intelligent Conveyor Belt '
    'Splice Health Monitoring & Predictive Maintenance</div>',
    unsafe_allow_html=True
)

st.divider()

# -----------------------------------------
# SIDEBAR
# -----------------------------------------

st.sidebar.title("⚙️ Control Panel")

st.sidebar.markdown("### Select Splice Joint")

joint_ids = sorted(data["joint_id"].unique())

selected_joint = st.sidebar.selectbox(
    "Choose joint",
    joint_ids
)

history = (
    data[data["joint_id"] == selected_joint]
    .sort_values("cycle")
    .copy()
)

st.sidebar.markdown("### Sensor Measurements")

st.sidebar.caption(
    "Adjust the simulated readings to analyze a condition."
)

sensor_values = {}

for feature in sensor_columns:

    minimum = float(data[feature].min())
    maximum = float(data[feature].max())
    default = float(history[feature].iloc[-1])

    padding = max((maximum - minimum) * 0.10, 0.1)

    sensor_values[feature] = st.sidebar.slider(
        feature.replace("_", " ").title(),
        min_value=minimum - padding,
        max_value=maximum + padding,
        value=float(np.clip(default,
                            minimum - padding,
                            maximum + padding)),
        step=max((maximum - minimum) / 200, 0.01)
    )

analyze = st.sidebar.button(
    "🔍 ANALYZE SPLICE HEALTH",
    type="primary",
    use_container_width=True
)

# -----------------------------------------
# HISTORICAL INFORMATION
# -----------------------------------------

st.subheader("📊 System Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Joints", len(joint_ids))
c2.metric("Sensor Parameters", len(sensor_columns))
c3.metric("Historical Records", len(data))
c4.metric("Forecast Horizon", "10 Cycles")

st.divider()

# -----------------------------------------
# CURRENT CONDITION PREDICTION
# -----------------------------------------

st.subheader("🧠 Current Splice Health Prediction")

input_df = pd.DataFrame(
    [sensor_values],
    columns=sensor_columns
)

condition = str(model.predict(input_df)[0])

probabilities = model.predict_proba(input_df)[0]

classes = list(model.classes_)

if "Critical" in classes:
    critical_index = classes.index("Critical")
    critical_risk = float(probabilities[critical_index])
else:
    st.error("Critical class is missing from the trained model.")
    st.stop()

a, b, c = st.columns(3)

a.metric("Predicted Condition", condition.upper())

b.metric(
    "Estimated Critical-Class Probability",
    f"{critical_risk * 100:.2f}%"
)

c.metric(
    "Selected Joint",
    selected_joint
)

# Display probabilities for all classes
st.markdown("#### Classification Probability")

prob_df = pd.DataFrame({
    "Condition": classes,
    "Probability (%)": probabilities * 100
})

st.bar_chart(
    prob_df.set_index("Condition")
)

# -----------------------------------------
# FUTURE RISK FORECASTING
# -----------------------------------------

st.divider()

st.subheader("🔮 Future Splice Deterioration Forecast")

if analyze:

    if len(history) < 9:
        st.warning("Insufficient historical readings.")
        st.stop()

    # Last nine historical estimated risks
    last_9 = list(
        history["critical_risk"].tail(9)
    )

    # Append current classifier risk
    risk_history = last_9 + [critical_risk]

    future_risks = []

    for step in range(10):

        forecast_input = pd.DataFrame(
            [risk_history],
            columns=lag_features
        )

        next_risk = float(
            forecast_model.predict(forecast_input)[0]
        )

        next_risk = float(np.clip(next_risk, 0, 1))

        future_risks.append(next_risk)

        risk_history.pop(0)
        risk_history.append(next_risk)

    future_cycles = np.arange(
        int(history["cycle"].max()) + 1,
        int(history["cycle"].max()) + 11
    )

    # -------------------------------------
    # FORECAST GRAPH
    # -------------------------------------

    fig = go.Figure()

    recent = history.tail(50)

    fig.add_trace(go.Scatter(
        x=recent["cycle"],
        y=recent["critical_risk"] * 100,
        mode="lines",
        name="Historical Risk",
        line=dict(color="#2196F3", width=3)
    ))

    fig.add_trace(go.Scatter(
        x=future_cycles,
        y=np.array(future_risks) * 100,
        mode="lines+markers",
        name="Future Forecast",
        line=dict(color="#FF5252", width=3, dash="dash")
    ))

    fig.add_vline(
        x=int(history["cycle"].max()),
        line_dash="dot",
        line_color="gray"
    )

    fig.update_layout(
        title="Historical vs Future Splice Risk",
        xaxis_title="Operating Cycle",
        yaxis_title="Estimated Critical-Class Probability (%)",
        yaxis_range=[0, 100],
        template="plotly_dark",
        height=480,
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)

    # -------------------------------------
    # FORECAST TABLE
    # -------------------------------------

    forecast_table = pd.DataFrame({
        "Future Cycle": future_cycles,
        "Estimated Critical Risk (%)":
            np.round(np.array(future_risks) * 100, 2)
    })

    st.markdown("### Future Prediction Details")

    st.dataframe(
        forecast_table,
        use_container_width=True,
        hide_index=True
    )

    # -------------------------------------
    # MAINTENANCE RECOMMENDATION
    # -------------------------------------

    maximum_risk = max(future_risks)

    st.markdown("### 🛠 Maintenance Recommendation")

    if maximum_risk >= 0.60:
        st.error(
            "HIGH ESTIMATED RISK: Prioritize a physical splice "
            "inspection and review sensor readings."
        )

    elif maximum_risk >= 0.30:
        st.warning(
            "MODERATE ESTIMATED RISK: Increase monitoring "
            "and schedule a physical inspection."
        )

    else:
        st.success(
            "LOW ESTIMATED RISK: Continue routine monitoring "
            "and scheduled inspections."
        )

    st.caption(
        "Risk bands are illustrative prototype settings, "
        "not validated industrial alarm thresholds."
    )

    # -------------------------------------
    # DOWNLOAD REPORT
    # -------------------------------------

    st.download_button(
        "⬇️ Download Forecast Report",
        data=forecast_table.to_csv(index=False),
        file_name="splice_forecast_report.csv",
        mime="text/csv"
    )

else:
    st.info(
        "Adjust sensor values in the sidebar and click "
        "'ANALYZE SPLICE HEALTH' to generate the future forecast."
    )

# -----------------------------------------
# HISTORICAL SENSOR ANALYSIS
# -----------------------------------------

st.divider()

st.subheader("📈 Historical Sensor Analysis")

selected_feature = st.selectbox(
    "Choose sensor parameter",
    sensor_columns
)

fig_sensor = go.Figure()

fig_sensor.add_trace(go.Scatter(
    x=history["cycle"],
    y=history[selected_feature],
    mode="lines",
    name=selected_feature,
    line=dict(color="#00BCD4", width=2)
))

fig_sensor.update_layout(
    title=f"{selected_feature.replace('_', ' ').title()} History",
    xaxis_title="Operating Cycle",
    yaxis_title=selected_feature,
    template="plotly_dark",
    height=380
)

st.plotly_chart(
    fig_sensor,
    use_container_width=True
)

# -----------------------------------------
# FOOTER
# -----------------------------------------

st.divider()

st.markdown("""
<div style="text-align:center; color:#888;">
    <b>CONVEYOR AI</b><br>
    Smart Conveyor Belt Splice Monitoring System<br>
    Machine Learning | Predictive Maintenance | Sensor Analytics
</div>
""", unsafe_allow_html=True)
