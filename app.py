import os
import io
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ── Config ───────────────────────────────────────────────────────────────────
BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
model            = joblib.load(os.path.join(BASE_DIR, "knn_heart_model.pkl"))
scaler           = joblib.load(os.path.join(BASE_DIR, "heart_scaler.pkl"))
expected_columns = joblib.load(os.path.join(BASE_DIR, "heart_columns.pkl"))

st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️", layout="wide")

# ── Session state ─────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🩺 Patient Details")
    age             = st.slider("Age", 18, 100, 40)
    sex             = st.selectbox("Sex", ["M", "F"])
    chest_pain      = st.selectbox(
        "Chest Pain Type", ["ATA", "NAP", "TA", "ASY"],
        help="ATA=Atypical Angina | NAP=Non-Anginal | TA=Typical Angina | ASY=Asymptomatic"
    )
    resting_bp      = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
    cholesterol     = st.number_input("Cholesterol (mg/dL)", 100, 600, 200)
    fasting_bs      = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1],
                                   format_func=lambda x: "Yes" if x == 1 else "No")
    resting_ecg     = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
    max_hr          = st.slider("Max Heart Rate", 60, 220, 150)
    exercise_angina = st.selectbox("Exercise-Induced Angina", ["Y", "N"],
                                   format_func=lambda x: "Yes" if x == "Y" else "No")
    oldpeak         = st.slider("Oldpeak (ST Depression)", 0.0, 6.0, 1.0)
    st_slope        = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

    st.divider()
    st.subheader("📏 BMI Calculator")
    height       = st.number_input("Height (cm)", 100, 250, 170)
    weight       = st.number_input("Weight (kg)", 30, 200, 70)
    bmi          = weight / ((height / 100) ** 2)
    bmi_category = ("Underweight" if bmi < 18.5 else
                    "Normal"      if bmi < 25   else
                    "Overweight"  if bmi < 30   else "Obese")
    st.metric("Your BMI", f"{bmi:.1f}", bmi_category)

    st.divider()
    predict_btn = st.button("🔍 Predict", use_container_width=True)
    if st.button("🗑️ Clear History", use_container_width=True):
        st.session_state.history = []
        st.success("History cleared!")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🏠 Prediction", "📊 Dataset Insights", "📜 Prediction History", "📖 Medical Glossary"
])

# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — Prediction
# ═════════════════════════════════════════════════════════════════════════════
with tab1:
    st.title("❤️ Heart Disease Risk Predictor")
    st.markdown("Fill in your details in the **sidebar** and click **Predict**.")

    if predict_btn:
        if cholesterol == 0:
            st.warning("⚠️ Cholesterol value seems invalid (0). Please enter a valid value.")
        elif resting_bp < 80:
            st.warning("⚠️ Resting BP seems too low. Please check.")
        else:
            raw_input = {
                "Age": age, "RestingBP": resting_bp, "Cholesterol": cholesterol,
                "FastingBS": fasting_bs, "MaxHR": max_hr, "Oldpeak": oldpeak,
                "Sex_" + sex: 1,
                "ChestPainType_" + chest_pain: 1,
                "RestingECG_" + resting_ecg: 1,
                "ExerciseAngina_" + exercise_angina: 1,
                "ST_Slope_" + st_slope: 1,
            }
            input_df = pd.DataFrame([raw_input])
            for col in expected_columns:
                if col not in input_df.columns:
                    input_df[col] = 0
            input_df     = input_df[expected_columns]
            scaled_input = scaler.transform(input_df)

            prediction = model.predict(scaled_input)[0]
            proba      = model.predict_proba(scaled_input)[0]
            risk_pct   = proba[1] * 100

            risk_label = ("🟢 Low Risk"      if risk_pct < 30 else
                          "🟡 Moderate Risk" if risk_pct < 60 else
                          "🔴 High Risk")

            st.session_state.history.append({
                "Age": age, "Sex": sex, "Chest Pain": chest_pain,
                "Resting BP": resting_bp, "Cholesterol": cholesterol,
                "Max HR": max_hr, "Oldpeak": oldpeak,
                "Risk %": round(risk_pct, 1),
                "Result": "High Risk" if prediction == 1 else "Low Risk",
            })

            # ── Result ───────────────────────────────────────────────────────
            st.divider()
            col1, col2 = st.columns(2)

            with col1:
                if prediction == 1:
                    st.error("⚠️ High Risk of Heart Disease")
                else:
                    st.success("✅ Low Risk of Heart Disease")

                st.metric("Risk Probability", f"{risk_pct:.1f}%", risk_label)

                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=risk_pct,
                    title={"text": "Risk Level"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar":  {"color": "#e74c3c" if risk_pct >= 60 else
                                          "#f39c12" if risk_pct >= 30 else "#2ecc71"},
                        "steps": [
                            {"range": [0,  30], "color": "#d5f5e3"},
                            {"range": [30, 60], "color": "#fef9e7"},
                            {"range": [60, 100], "color": "#fadbd8"},
                        ],
                    },
                    number={"suffix": "%"},
                ))
                fig_gauge.update_layout(height=280, margin=dict(t=40, b=0, l=20, r=20))
                st.plotly_chart(fig_gauge, use_container_width=True)

            with col2:
                st.subheader("📋 Your Input Summary")
                summary = {
                    "Age": age, "Sex": sex, "Chest Pain": chest_pain,
                    "Resting BP": f"{resting_bp} mm Hg",
                    "Cholesterol": f"{cholesterol} mg/dL",
                    "Fasting BS > 120": "Yes" if fasting_bs else "No",
                    "Resting ECG": resting_ecg,
                    "Max HR": max_hr,
                    "Exercise Angina": "Yes" if exercise_angina == "Y" else "No",
                    "Oldpeak": oldpeak, "ST Slope": st_slope,
                    "BMI": f"{bmi:.1f} ({bmi_category})",
                }
                st.table(pd.DataFrame(summary.items(), columns=["Parameter", "Value"]))

            # ── Compare with dataset ──────────────────────────────────────────
            st.divider()
            st.subheader("📌 How Your Values Compare to Dataset Averages")
            csv_path = os.path.join(BASE_DIR, "heart.csv")
            if os.path.exists(csv_path):
                df_ref       = pd.read_csv(csv_path)
                numeric_cols = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
                user_vals    = [age, resting_bp, cholesterol, max_hr, oldpeak]
                avg_vals     = [df_ref[c].mean() for c in numeric_cols]

                fig_bar = go.Figure()
                fig_bar.add_trace(go.Bar(name="Your Values",     x=numeric_cols, y=user_vals, marker_color="#3498db"))
                fig_bar.add_trace(go.Bar(name="Dataset Average", x=numeric_cols, y=avg_vals,  marker_color="#95a5a6"))
                fig_bar.update_layout(barmode="group", height=320,
                                      margin=dict(t=20, b=20, l=20, r=20),
                                      legend=dict(orientation="h", y=1.1))
                st.plotly_chart(fig_bar, use_container_width=True)

                # ── Similar patients ──────────────────────────────────────────
                st.divider()
                st.subheader("👥 Similar Patients in Dataset")
                similar = df_ref[
                    (df_ref["Age"].between(age - 5, age + 5)) &
                    (df_ref["Sex"] == sex) &
                    (df_ref["ChestPainType"] == chest_pain)
                ]
                if len(similar) == 0:
                    similar = df_ref[df_ref["Age"].between(age - 5, age + 5)]

                total_sim = len(similar)
                hd_sim    = int(similar["HeartDisease"].sum())
                st.markdown(
                    f"Found **{total_sim}** similar patients (±5 yrs age, same sex & chest pain type). "
                    f"**{hd_sim} ({hd_sim/total_sim*100:.1f}%)** had heart disease."
                )
                fig_sim = px.pie(
                    values=[hd_sim, total_sim - hd_sim],
                    names=["Heart Disease", "No Heart Disease"],
                    color_discrete_sequence=["#e74c3c", "#2ecc71"],
                    hole=0.4,
                )
                fig_sim.update_layout(height=280, margin=dict(t=20, b=20, l=20, r=20))
                st.plotly_chart(fig_sim, use_container_width=True)

            # ── Health tips ───────────────────────────────────────────────────
            st.divider()
            st.subheader("💡 Personalised Health Tips")
            tips = []
            if prediction == 1:
                tips.append("🔴 **Consult a cardiologist** as soon as possible.")
            if cholesterol > 240:
                tips.append("🧈 Cholesterol is **high** (>240 mg/dL). Reduce saturated fats and consider medication.")
            if resting_bp > 140:
                tips.append("🩸 Blood pressure is **elevated** (>140 mm Hg). Reduce salt intake and manage stress.")
            if bmi >= 30:
                tips.append("⚖️ BMI indicates **obesity**. A structured weight-loss plan reduces cardiac risk.")
            elif bmi >= 25:
                tips.append("⚖️ You are **overweight**. Regular exercise and a balanced diet will help.")
            if fasting_bs == 1:
                tips.append("🍬 High fasting blood sugar detected. Monitor for **diabetes** and follow a low-sugar diet.")
            if exercise_angina == "Y":
                tips.append("🏃 Exercise-induced angina is a warning sign. Avoid strenuous activity until evaluated.")
            if oldpeak > 2:
                tips.append("📉 High ST depression (Oldpeak > 2) suggests possible ischemia. Seek medical evaluation.")
            if max_hr < 100:
                tips.append("💓 Low max heart rate may indicate reduced cardiac fitness. Gradual aerobic exercise helps.")
            if not tips:
                tips.append("✅ Your values look healthy! Keep up regular exercise and a balanced diet.")
                tips.append("🩺 Schedule annual checkups to stay on top of your heart health.")
            for tip in tips:
                st.markdown(f"- {tip}")

            # ── PDF-style text report download ────────────────────────────────
            st.divider()
            st.subheader("📥 Download Report")
            report_lines = [
                "HEART DISEASE RISK REPORT",
                "=" * 40,
                f"Result      : {'High Risk' if prediction == 1 else 'Low Risk'}",
                f"Risk %      : {risk_pct:.1f}%",
                "",
                "PATIENT INPUTS",
                "-" * 40,
            ]
            for k, v in summary.items():
                report_lines.append(f"{k:<22}: {v}")
            report_lines += ["", "HEALTH TIPS", "-" * 40]
            for tip in tips:
                clean = tip.replace("**", "")
                report_lines.append(f"• {clean}")
            report_lines.append("\nNote: This is an AI-based prediction. Always consult a doctor.")
            report_text = "\n".join(report_lines)

            st.download_button(
                label="⬇️ Download Report (.txt)",
                data=report_text,
                file_name="heart_risk_report.txt",
                mime="text/plain",
                use_container_width=True,
            )

    else:
        st.info("👈 Fill in your details in the sidebar and click **Predict** to see your results.")

# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — Dataset Insights
# ═════════════════════════════════════════════════════════════════════════════
with tab2:
    st.title("📊 Dataset Insights")
    csv_path = os.path.join(BASE_DIR, "heart.csv")

    if not os.path.exists(csv_path):
        st.warning("heart.csv not found in the app directory.")
    else:
        df = pd.read_csv(csv_path)

        total    = len(df)
        hd_count = int(df["HeartDisease"].sum())
        avg_age  = df["Age"].mean()
        avg_chol = df["Cholesterol"].mean()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Patients",      total)
        k2.metric("Heart Disease Cases", f"{hd_count} ({hd_count/total*100:.1f}%)")
        k3.metric("Average Age",         f"{avg_age:.1f} yrs")
        k4.metric("Avg Cholesterol",     f"{avg_chol:.0f} mg/dL")

        st.divider()
        c1, c2 = st.columns(2)

        with c1:
            st.subheader("Age Distribution")
            fig1 = px.histogram(df, x="Age", color="HeartDisease",
                                color_discrete_map={0: "#2ecc71", 1: "#e74c3c"},
                                labels={"HeartDisease": "Heart Disease"},
                                barmode="overlay", opacity=0.7)
            fig1.update_layout(height=320, margin=dict(t=20, b=20, l=20, r=20))
            st.plotly_chart(fig1, use_container_width=True)

        with c2:
            st.subheader("Cholesterol by Heart Disease")
            fig2 = px.box(df, x="HeartDisease", y="Cholesterol",
                          color="HeartDisease",
                          color_discrete_map={0: "#2ecc71", 1: "#e74c3c"},
                          labels={"HeartDisease": "Heart Disease (0=No, 1=Yes)"})
            fig2.update_layout(height=320, margin=dict(t=20, b=20, l=20, r=20), showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)

        c3, c4 = st.columns(2)

        with c3:
            st.subheader("Chest Pain Type vs Heart Disease")
            cp_counts = df.groupby(["ChestPainType", "HeartDisease"]).size().reset_index(name="Count")
            fig3 = px.bar(cp_counts, x="ChestPainType", y="Count", color="HeartDisease",
                          color_discrete_map={0: "#2ecc71", 1: "#e74c3c"},
                          barmode="group", labels={"HeartDisease": "Heart Disease"})
            fig3.update_layout(height=320, margin=dict(t=20, b=20, l=20, r=20))
            st.plotly_chart(fig3, use_container_width=True)

        with c4:
            st.subheader("Max HR vs Age")
            fig4 = px.scatter(df, x="Age", y="MaxHR", color="HeartDisease",
                              color_discrete_map={0: "#2ecc71", 1: "#e74c3c"},
                              opacity=0.6, labels={"HeartDisease": "Heart Disease"})
            fig4.update_layout(height=320, margin=dict(t=20, b=20, l=20, r=20))
            st.plotly_chart(fig4, use_container_width=True)

        st.divider()
        c5, c6 = st.columns(2)

        with c5:
            st.subheader("Sex-wise Heart Disease Breakdown")
            sex_counts = df.groupby(["Sex", "HeartDisease"]).size().reset_index(name="Count")
            fig5 = px.bar(sex_counts, x="Sex", y="Count", color="HeartDisease",
                          color_discrete_map={0: "#2ecc71", 1: "#e74c3c"},
                          barmode="group", labels={"HeartDisease": "Heart Disease"})
            fig5.update_layout(height=320, margin=dict(t=20, b=20, l=20, r=20))
            st.plotly_chart(fig5, use_container_width=True)

        with c6:
            st.subheader("ST Slope vs Heart Disease")
            slope_counts = df.groupby(["ST_Slope", "HeartDisease"]).size().reset_index(name="Count")
            fig6 = px.bar(slope_counts, x="ST_Slope", y="Count", color="HeartDisease",
                          color_discrete_map={0: "#2ecc71", 1: "#e74c3c"},
                          barmode="group", labels={"HeartDisease": "Heart Disease"})
            fig6.update_layout(height=320, margin=dict(t=20, b=20, l=20, r=20))
            st.plotly_chart(fig6, use_container_width=True)

        st.divider()
        st.subheader("Correlation Heatmap (Numeric Features)")
        numeric_df = df.select_dtypes(include=[np.number])
        corr = numeric_df.corr()
        fig7 = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
        fig7.update_layout(height=420, margin=dict(t=20, b=20, l=20, r=20))
        st.plotly_chart(fig7, use_container_width=True)

# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — Prediction History
# ═════════════════════════════════════════════════════════════════════════════
with tab3:
    st.title("📜 Prediction History")

    if not st.session_state.history:
        st.info("No predictions yet. Go to the **Prediction** tab and run a prediction.")
    else:
        hist_df = pd.DataFrame(st.session_state.history)
        hist_df.index = range(1, len(hist_df) + 1)
        hist_df.index.name = "#"

        def colour_result(val):
            color = "#fadbd8" if val == "High Risk" else "#d5f5e3"
            return f"background-color: {color}"

        st.dataframe(
            hist_df.style.map(colour_result, subset=["Result"]),
            use_container_width=True,
        )

        # Summary stats
        high = sum(1 for r in st.session_state.history if r["Result"] == "High Risk")
        low  = len(st.session_state.history) - high
        h1, h2, h3 = st.columns(3)
        h1.metric("Total Predictions", len(st.session_state.history))
        h2.metric("High Risk",  high)
        h3.metric("Low Risk",   low)

        if len(hist_df) > 1:
            st.subheader("Risk % Trend Across Predictions")
            fig_trend = px.line(hist_df, y="Risk %", markers=True)
            fig_trend.add_hline(y=60, line_dash="dash", line_color="red",
                                annotation_text="High Risk threshold")
            fig_trend.add_hline(y=30, line_dash="dash", line_color="orange",
                                annotation_text="Moderate Risk threshold")
            fig_trend.update_layout(height=320, margin=dict(t=20, b=20, l=20, r=20))
            st.plotly_chart(fig_trend, use_container_width=True)

        # Download history CSV
        csv_buf = io.StringIO()
        hist_df.to_csv(csv_buf)
        st.download_button(
            label="⬇️ Download History (.csv)",
            data=csv_buf.getvalue(),
            file_name="prediction_history.csv",
            mime="text/csv",
            use_container_width=True,
        )

# ═════════════════════════════════════════════════════════════════════════════
# TAB 4 — Medical Glossary
# ═════════════════════════════════════════════════════════════════════════════
with tab4:
    st.title("📖 Medical Glossary")
    st.markdown("Simple explanations of every term used in this app.")

    glossary = {
        "Age": "Patient's age in years. Risk of heart disease increases with age.",
        "Sex": "Biological sex. M = Male, F = Female. Males generally have higher risk.",
        "Chest Pain Type (ChestPainType)": (
            "**ATA** (Atypical Angina) — chest pain not typical of heart disease.\n\n"
            "**NAP** (Non-Anginal Pain) — chest pain unrelated to the heart.\n\n"
            "**TA** (Typical Angina) — classic chest pain caused by reduced blood flow.\n\n"
            "**ASY** (Asymptomatic) — no chest pain; often the most dangerous as it goes unnoticed."
        ),
        "Resting Blood Pressure (RestingBP)": (
            "Blood pressure measured at rest (mm Hg). Normal is below 120/80. "
            "Above 140 is considered hypertension and increases cardiac risk."
        ),
        "Cholesterol": (
            "Amount of cholesterol in blood (mg/dL). "
            "Below 200 is desirable, 200–239 is borderline high, 240+ is high."
        ),
        "Fasting Blood Sugar (FastingBS)": (
            "Blood sugar level after fasting. "
            "1 = above 120 mg/dL (possible diabetes), 0 = normal. "
            "High blood sugar damages blood vessels and increases heart disease risk."
        ),
        "Resting ECG (RestingECG)": (
            "Electrocardiogram result at rest.\n\n"
            "**Normal** — no abnormalities.\n\n"
            "**ST** — ST-T wave abnormality (possible ischemia).\n\n"
            "**LVH** — Left Ventricular Hypertrophy (thickened heart muscle)."
        ),
        "Max Heart Rate (MaxHR)": (
            "Maximum heart rate achieved during exercise. "
            "Lower values may indicate reduced cardiac fitness or blockages."
        ),
        "Exercise-Induced Angina (ExerciseAngina)": (
            "Chest pain triggered by physical activity. "
            "Y = Yes (warning sign of coronary artery disease), N = No."
        ),
        "Oldpeak (ST Depression)": (
            "ST segment depression measured during exercise vs rest on ECG. "
            "Higher values (>2) suggest significant ischemia (reduced blood flow to heart)."
        ),
        "ST Slope": (
            "Slope of the ST segment during peak exercise.\n\n"
            "**Up** — upsloping (generally normal).\n\n"
            "**Flat** — flat (borderline, may indicate ischemia).\n\n"
            "**Down** — downsloping (most concerning, strong indicator of heart disease)."
        ),
        "BMI (Body Mass Index)": (
            "Weight (kg) / Height² (m). "
            "Below 18.5 = Underweight | 18.5–24.9 = Normal | 25–29.9 = Overweight | 30+ = Obese. "
            "Obesity significantly increases heart disease risk."
        ),
        "KNN (K-Nearest Neighbours)": (
            "The machine learning algorithm used in this app. "
            "It predicts your risk by comparing your values to the K most similar patients in the training dataset."
        ),
    }

    for term, explanation in glossary.items():
        with st.expander(f"📌 {term}"):
            st.markdown(explanation)

    st.divider()
    st.caption("⚠️ This app is for educational purposes only. Always consult a qualified medical professional for diagnosis and treatment.")
