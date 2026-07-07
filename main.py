import pandas as pd
import numpy as np
import streamlit as st

from helper import DEFAULT_PIPELINE_PATH, get_feature_names, load_pipeline, predict_one
import feature_info as fi

st.set_page_config(page_title="Mortality Predictor", page_icon="🩺", layout="centered")

st.markdown(
    """
    <style>
    .stApp { background-color: #0e1117; }
    div[data-testid="stForm"] {
        background-color: #161b22;
        padding: 2rem;
        border-radius: 16px;
        border: 1px solid #262c36;
    }
    .risk-card {
        padding: 1.5rem;
        border-radius: 14px;
        text-align: center;
        margin-top: 1rem;
    }
    .risk-high { background-color: #3b1414; border: 1px solid #e5484d; }
    .risk-low { background-color: #0f2e1c; border: 1px solid #2fb767; }
    .risk-title { font-size: 1.3rem; font-weight: 700; margin-bottom: 0.3rem; }
    .risk-sub { color: #a1a1aa; font-size: 0.95rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🩺 Breast Cancer — 10-Year Mortality Predictor")
st.caption("Fill in the patient's data below using the optimized clinical input controls.")

try:
    pipeline = load_pipeline(DEFAULT_PIPELINE_PATH)
except FileNotFoundError:
    st.error("Couldn't find the pipeline `.pkl` file. Place it next to main.py, then rerun.")
    st.stop()
except Exception as e:
    st.error(f"Couldn't load the pipeline: {e}")
    st.stop()

feature_names = get_feature_names(pipeline)
if not feature_names:
    st.error("This pipeline doesn't expose feature names. Ensure it was fit on a pandas DataFrame.")
    st.stop()

ui = {}

with st.form("prediction_form"):
    
    # ==========================================
    # 1. PATIENT INFORMATION
    # ==========================================
    st.header("👤 Patient Information")
    col1, col2 = st.columns(2)
    with col1:
        ui["age_at_diagnosis"] = st.slider("🎂 Age at Diagnosis", min_value=18, max_value=100, value=50)
    with col2:
        ui["inferred_menopausal_state"] = st.selectbox("🚻 Menopausal State", options=["Premenopausal", "Postmenopausal"])
    
    st.caption("ℹ️ **Sex:** Female (Fixed dataset constraint)")
    st.markdown("---")

    # ==========================================
    # 2. TUMOR & CANCER CHARACTERISTICS
    # ==========================================
    st.header("🩺 Tumor & Cancer Characteristics")
    col3, col4 = st.columns(2)
    with col3:
        ui["tumor_size"] = st.slider("📏 Tumor Size (mm)", min_value=0, max_value=200, value=20)
        ui["lymph_nodes_examined_positive"] = st.number_input("🧪 Lymph Nodes Examined Positive", min_value=0, max_value=60, value=0, step=1)
    with col4:
        ui["tumor_stage"] = st.selectbox("📍 Tumor Stage", options=["Stage 1", "Stage 2", "Stage 3", "Stage 4"])
        ui["nottingham_prognostic_index"] = st.slider("🧪 Nottingham Prognostic Index", min_value=1.0, max_value=8.0, value=3.0, step=0.1)
        ui["neoplasm_histologic_grade"] = st.slider("🔬 Neoplasm Histologic Grade", min_value=1, max_value=3, value=2)

    ui["tumor_other_histologic_subtype"] = st.selectbox("🧫 Tumor Histologic Subtype", options=[s.title().replace("_", "/") for s in fi.SUBTYPE_OPTIONS])
    st.markdown("---")

    # ==========================================
    # 3. MOLECULAR & GENETIC INFORMATION
    # ==========================================
    st.header("🧬 Molecular & Genetic Information")
    
    st.markdown("**Hormone Receptors**")
    col5, col6, col7 = st.columns(3)
    with col5:
        ui["er_status"] = st.radio("🧬 ER Status", options=["Yes", "No"], horizontal=True)
    with col6:
        ui["pr_status"] = st.radio("🧬 PR Status", options=["Yes", "No"], horizontal=True)
    with col7:
        ui["her2_status"] = st.radio("🧬 HER2 Status", options=["Yes", "No"], horizontal=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    col5a, _ = st.columns(2)
    with col5a:
        ui["her2_status_measured_by_snp6"] = st.radio("🧬 HER2 Status (SNP6)", options=["Gain", "Loss", "Neutral"], index=2, horizontal=True)

    ui["mutation_count"] = st.slider("🧬 Mutation Count", min_value=0, max_value=250, value=10)
    
    col8, col9 = st.columns(2)
    with col8:
        ui["pam50"] = st.selectbox("🧬 PAM50 Subtype", options=[p.title().replace("_", " ") for p in fi.PAM50_OPTIONS])
    with col9:
        ui["integrative_cluster"] = st.selectbox("🧬 Integrative Cluster", options=fi.CLUSTER_OPTIONS)
    st.markdown("---")

    # ==========================================
    # 4. TREATMENT INFORMATION
    # ==========================================
    st.header("💊 Treatment Information")
    col10, col11, col12 = st.columns(3)
    with col10:
        ui["chemotherapy"] = st.radio("💉 Chemotherapy", options=["Yes", "No"], horizontal=True)
    with col11:
        ui["hormone_therapy"] = st.radio("💊 Hormone Therapy", options=["Yes", "No"], horizontal=True)
    with col12:
        ui["radio_therapy"] = st.radio("☢️ Radiotherapy", options=["Yes", "No"], horizontal=True)
        
    col11a, _ = st.columns(2)
    with col11a:
        ui["cohort"] = st.number_input("📋 Cohort", min_value=1, max_value=10, value=1, step=1)

    submitted = st.form_submit_button("🔬 Analyze Patient & Predict Survival", use_container_width=True)

if submitted:
    try:
        # Step A: Apply Capping Calculations directly from your Jupyter Notebook
        raw_tumor_size = float(ui["tumor_size"])
        raw_lymph_nodes = float(ui["lymph_nodes_examined_positive"])
        raw_mutation_count = float(ui["mutation_count"])
        
        capped_lymph_nodes = np.clip(raw_lymph_nodes, 0.0, 11.0)
        capped_mutation_count = np.clip(raw_mutation_count, 0.0, 28.0)
        capped_tumor_size = np.clip(raw_tumor_size, 0.0, 56.5)

        binary_map = {"Yes": 1.0, "No": 0.0}
        
        # Step B: Build Flat Row Dict
        raw_data = {
            "age_at_diagnosis": float(ui["age_at_diagnosis"]),
            "sex": 1.0,
            "inferred_menopausal_state": 1.0 if ui["inferred_menopausal_state"] == "Postmenopausal" else 0.0,
            "neoplasm_histologic_grade": float(ui["neoplasm_histologic_grade"]),
            "tumor_size": capped_tumor_size,
            "tumor_stage": float(ui["tumor_stage"].split()[-1]),
            "lymph_nodes_examined_positive": capped_lymph_nodes,
            "nottingham_prognostic_index": float(ui["nottingham_prognostic_index"]),
            "er_status": binary_map[ui["er_status"]],
            "pr_status": binary_map[ui["pr_status"]],
            "her2_status": binary_map[ui["her2_status"]],
            "her2_status_measured_by_snp6": fi.clean_suffix(ui["her2_status_measured_by_snp6"]),
            "mutation_count": capped_mutation_count,
            "chemotherapy": binary_map[ui["chemotherapy"]],
            "hormone_therapy": binary_map[ui["hormone_therapy"]],
            "radio_therapy": binary_map[ui["radio_therapy"]],
            "cohort": float(ui["cohort"]),
            "tumor_other_histologic_subtype": fi.clean_suffix(ui["tumor_other_histologic_subtype"]),
            "pam50_+_claudin-low_subtype": fi.clean_suffix(ui["pam50"]),
            "integrative_cluster": fi.clean_suffix(ui["integrative_cluster"]),
            "mutation_count_log": np.log1p(capped_mutation_count),
            "tumor_size_log": np.log1p(capped_tumor_size)
        }
        
        df_raw = pd.DataFrame([raw_data])
        
        # Step C: Encode Categories using Pandas Dummies
        categorical_cols = [
            "her2_status_measured_by_snp6", 
            "tumor_other_histologic_subtype", 
            "pam50_+_claudin-low_subtype", 
            "integrative_cluster"
        ]
        df_encoded = pd.get_dummies(df_raw, columns=categorical_cols)
        df_encoded.columns = df_encoded.columns.str.lower().str.replace(' ', '_')
        
        # Step D: Align Column Sequence and Flatten the Dictionary
        df_final = df_encoded.reindex(columns=feature_names, fill_value=0.0)
        
        # FIX: Added .iloc[0] to collapse into a clean, flat dictionary payload
        inputs = df_final.iloc[0].to_dict()

        # Step E: Trigger helper execution
        result = predict_one(pipeline, feature_names, inputs)
        risk_class = "risk-high" if result["prediction"] == 1 else "risk-low"
        risk_label = "⚠️ High Risk — Predicted death within 10 years" if result["prediction"] == 1 \
            else "✅ Low Risk — Predicted survival"

        prob_text = ""
        if result["probability_died"] is not None:
            p = result["probability_died"]
            prob_text = f"Probability of death within 10 years: <b>{p*100:.1f}%</b>"

        st.markdown(
            f"""
            <div class="risk-card {risk_class}">
                <div class="risk-title">{risk_label}</div>
                <div class="risk-sub">{prob_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if result["probability_died"] is not None:
            st.progress(min(max(result["probability_died"], 0.0), 1.0))

        with st.expander("Show processed input row sent to the model"):
            st.dataframe(pd.DataFrame([inputs]), use_container_width=True)

    except Exception as e:
        st.error(f"Prediction failed: {e}")
