import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import sys

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from liver_core import (
    load_dataset, train_models, predict_one, normalize_input_columns,
    EXPECTED_FEATURES, NUMERIC_FEATURES, TARGET_CANDIDATES
)

st.set_page_config(page_title="LiverCare | Clinical Screening", page_icon="🩺", layout="wide")

st.markdown("""
<style>
.main {background:#f7f9fc;}
.block-container {padding-top:1.4rem; padding-bottom:2rem;}
.hero {padding:1.4rem 1.6rem; border-radius:16px; background:linear-gradient(110deg,#12345a,#176b78); color:white;}
.hero h1 {color:white; margin:0;}
.hero p {color:#e8f3f7; margin:.35rem 0 0 0;}
.small-note {font-size:.88rem;color:#64748b;}
.metric-card {background:white;border:1px solid #e6ebf2;border-radius:12px;padding:14px;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>🩺 LiverCare</h1><p>Clinical screening • Model comparison • Follow-up monitoring</p></div>', unsafe_allow_html=True)
st.caption("For screening support and educational use. Not a medical diagnosis.")

with st.sidebar:
    st.header("Data")
    st.write("The full 30,691-record dataset is used for model training.")
    uploaded = st.file_uploader("Upload the full dataset CSV (optional)", type=["csv"])
    st.divider()
    st.write("Target: `Result`")
    st.write("Clinical inputs: age, gender and liver function measurements.")
    st.write("Models: Gradient Boosting, QSVM and Quantum-Classical Hybrid.")

@st.cache_data(show_spinner=False)
def get_data(file_bytes):
    if file_bytes is not None:
        import io
        raw = file_bytes
        decoded = None
        for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin1"):
            try:
                decoded = pd.read_csv(io.BytesIO(raw), encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
        if decoded is None:
            raise ValueError("Could not read the uploaded CSV. Save it as UTF-8 CSV and upload again.")
        if len(decoded) < 30000:
            raise ValueError(
                f"Please upload the full LPD dataset (expected about 30,691 rows). "
                f"The selected file contains only {len(decoded):,} rows."
            )
        return load_dataset(decoded)
    df_full, X_full, y_full, feature_map_full = load_dataset(None)
    if len(df_full) < 30000:
        raise ValueError(
            f"The downloaded CSV contains only {len(df_full):,} patient records. "
            "The full LPD training file with about 30,691 records is required."
        )
    return df_full, X_full, y_full, feature_map_full

try:
    df, X, y, feature_map = get_data(uploaded.getvalue() if uploaded else None)
    st.success(f"Loaded {len(df):,} patient records and {X.shape[1]} clinical features.")
    st.caption("Dataset: Liver Patient Dataset (LPD), 30,691-record training file.")
except Exception as e:
    st.warning("Dataset is not loaded yet.")
    st.error(str(e))
    st.markdown("""
    **To continue:** connect to the internet and restart the app. The full LPD dataset downloads through KaggleHub. Alternatively, download the full `Liver Patient Dataset (LPD)_train.csv` from [Kaggle](https://www.kaggle.com/datasets/abhi8923shriv/liver-disease-patient-dataset) and upload it here.
    """)
    st.stop()

with st.spinner("Training the three selected models on the full dataset..."):
    @st.cache_resource(show_spinner=False)
    def get_models(data_hash, _X, _y):
        return train_models(_X, _y)
    import hashlib
    data_hash = hashlib.md5(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()
    results = get_models(data_hash, X, y)

scores = results["metrics"].copy()
scores["Accuracy"] = scores["Accuracy"].map(lambda x: f"{x:.1%}")
scores["Precision"] = scores["Precision"].map(lambda x: f"{x:.1%}")
scores["Recall"] = scores["Recall"].map(lambda x: f"{x:.1%}")
scores["F1"] = scores["F1"].map(lambda x: f"{x:.1%}")
scores["ROC-AUC"] = scores["ROC-AUC"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "N/A")


def show_support_guidance(predicted_disease: bool):
    st.subheader("Next steps and liver-health guidance")
    st.warning(
        "This model result is a screening output, not a confirmed diagnosis. "
        "It cannot identify the cause or stage of liver disease. Please arrange "
        "a review with a qualified doctor and take the original laboratory report."
    )
    if predicted_disease:
        st.markdown("**The model classified this input in the liver-disease class.**")
        st.markdown("### What to do next")
        st.markdown("""
        - **Book a medical appointment:** Ask a doctor to interpret the LFT results together
          with your history, examination and any other required tests. Do not rely on this
          prediction alone.
        - **Avoid alcohol until medically reviewed:** Alcohol can worsen some liver
          conditions. Ask your clinician whether complete avoidance is needed for you.
        - **Do not self-medicate:** Avoid starting herbal remedies, detox products or
          supplements marketed for liver cleansing. Some can injure the liver. Do not stop
          prescribed medicines without speaking to the prescriber.
        - **Choose supportive habits:** Prefer balanced meals, vegetables, fruit, whole
          grains and appropriate portions. Limit sugary drinks and highly processed foods.
        - **Stay physically active as appropriate:** Regular activity can support metabolic
          health. Ask your clinician what level is safe for you, especially if you feel unwell.
        - **Discuss prevention:** Ask whether hepatitis A/B vaccination, hepatitis testing,
          repeat liver tests, imaging or specialist referral is appropriate for your situation.
        - **Keep a record:** Bring previous blood reports and a list of medicines, supplements,
          alcohol intake and symptoms to your appointment.
        """)
    else:
        st.markdown("**The model classified this input in the no-liver-disease class.**")
        st.markdown("""
        - This does **not** rule out liver disease, especially if symptoms or abnormal blood
          results are present.
        - Continue routine healthcare and discuss abnormal results with a clinician.
        - Support liver health with balanced meals, regular physical activity, avoiding
          excessive alcohol and avoiding unreviewed supplements or detox products.
        - Seek medical advice if symptoms persist or new symptoms develop.
        """)

    st.markdown("### When to seek urgent medical care")
    st.error(
        "Seek urgent medical assessment for yellow skin or eyes (jaundice), new confusion "
        "or unusual drowsiness, vomiting blood, black/tarry stools, severe or rapidly "
        "increasing abdominal swelling, or severe persistent abdominal pain. If symptoms "
        "are severe or rapidly worsening, use local emergency services."
    )
    st.caption(
        "Educational information only. These measures do not cure or stop every liver "
        "condition; prevention and treatment depend on the underlying cause and must be "
        "guided by a healthcare professional."
    )


p1, p2, p3, p4 = st.tabs(["Overview", "Predict", "Model evaluation", "Monitoring log"])

with p1:
    st.subheader("Dataset overview")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Patient records", f"{len(df):,}")
    c2.metric("Input features", str(X.shape[1]))
    c3.metric("Disease-positive", f"{int((y==1).sum()):,}")
    c4.metric("No disease", f"{int((y==0).sum()):,}")
    duplicate_rows = int(df.duplicated().sum())
    st.caption(f"Exact duplicate rows in source data: {duplicate_rows:,}. Review duplicates before final research reporting.")
    st.subheader("Class distribution")
    dist = y.value_counts().rename(index={0:"No liver disease",1:"Liver disease"}).rename("Records")
    st.bar_chart(dist)
    st.subheader("Selected model comparison")
    st.dataframe(scores, use_container_width=True, hide_index=True)
    st.caption("All three models are assessed on the same stratified held-out test sample.")

with p2:
    st.subheader("Clinical screening")
    st.write("Enter the same clinical variables used by the Liver Patient Dataset. Use values from an actual lab report.")
    chosen = st.selectbox("Prediction model", list(results["models"].keys()), index=list(results["models"].keys()).index("Quantum-Classical Hybrid Ensemble") if "Quantum-Classical Hybrid Ensemble" in results["models"] else 0)
    with st.form("prediction_form"):
        a,b,c = st.columns(3)
        age = a.number_input("Age (years)", min_value=1, max_value=120, value=45)
        gender = b.selectbox("Gender", ["Male","Female"])
        tb = c.number_input("Total Bilirubin", min_value=0.0, value=1.0, step=0.1)
        a,b,c = st.columns(3)
        db = a.number_input("Direct Bilirubin", min_value=0.0, value=0.3, step=0.1)
        alk = b.number_input("Alkaline Phosphotase", min_value=0.0, value=200.0, step=1.0)
        sgpt = c.number_input("SGPT / ALT", min_value=0.0, value=30.0, step=1.0)
        a,b,c = st.columns(3)
        sgot = a.number_input("SGOT / AST", min_value=0.0, value=35.0, step=1.0)
        proteins = b.number_input("Total Proteins", min_value=0.0, value=6.5, step=0.1)
        albumin = c.number_input("Albumin", min_value=0.0, value=3.5, step=0.1)
        ag = st.number_input("A/G Ratio", min_value=0.0, value=1.0, step=0.1)
        submitted = st.form_submit_button("Run screening", type="primary", use_container_width=True)
    if submitted:
        vals = {
            "Age of the patient": age, "Gender of the patient": gender,
            "Total Bilirubin": tb, "Direct Bilirubin": db,
            "Alkphos Alkaline Phosphotase": alk,
            "Sgpt Alamine Aminotransferase": sgpt,
            "Sgot Aspartate Aminotransferase": sgot,
            "Total Protiens": proteins, "ALB Albumin": albumin,
            "A/G Ratio": ag
        }
        try:
            label, probability = predict_one(results["models"][chosen], vals, feature_map)
            st.subheader("Model output")
            if probability is not None:
                st.metric("Estimated model probability for liver-disease class", f"{probability:.1%}")
                st.progress(float(np.clip(probability,0,1)))
            if label == 1:
                st.warning("The selected model classifies this input as the liver-disease class. Please arrange clinical assessment; this result is not a diagnosis.")
            else:
                st.success("The selected model classifies this input as the no-liver-disease class. A negative model output does not rule out disease.")
            show_support_guidance(predicted_disease=(label == 1))
            st.caption("Risk bands are intentionally not assigned: the dataset target is binary and does not contain validated disease-severity labels.")
        except Exception as e:
            st.error(f"Could not generate prediction: {e}")

with p3:
    st.subheader("Model evaluation")
    st.caption("Models evaluated: Gradient Boosting, Quantum Kernel SVM and Quantum-Classical Hybrid Ensemble.")
    st.caption(
        f"Gradient Boosting and the hybrid model's classical components use all "
        f"{results['full_training_size']:,} training records. QSVM uses a stratified "
        f"{results['quantum_training_size']:,}-record training subset because quantum-kernel "
        f"simulation scales quadratically. All three models are evaluated on the complete "
        f"{results['evaluation_size']:,}-record held-out test partition."
    )
    with st.expander("Quantum model details"):
        st.markdown("""
        - **Quantum Kernel SVM (QSVM):** uses a four-qubit quantum feature map to calculate a kernel matrix for an SVM.
        - **Quantum-Classical Hybrid Ensemble:** combines full-training-set Logistic Regression and Random Forest with QSVM probabilities. The QSVM component uses a stratified training subset.
        """)
        st.caption("Quantum circuits are simulated locally with a state-vector simulator; no quantum hardware connection is required.")
    st.dataframe(results["metrics"].style.format({
        "Accuracy":"{:.3f}", "Precision":"{:.3f}", "Recall":"{:.3f}", "F1":"{:.3f}", "ROC-AUC":"{:.3f}"
    }), use_container_width=True)
    model_name = st.selectbox("Inspect confusion matrix for", list(results["models"].keys()))
    cm = results["confusion"][model_name]
    cm_df = pd.DataFrame(cm, index=["Actual: no disease","Actual: disease"], columns=["Predicted: no disease","Predicted: disease"])
    st.write("Confusion matrix")
    st.dataframe(cm_df, use_container_width=True)
    st.write("Classification report")
    st.code(results["reports"][model_name], language="text")
    st.download_button("Download metrics CSV", results["metrics"].to_csv(index=True).encode("utf-8"), "model_metrics.csv", "text/csv")
    st.caption("The evaluation uses only the held-out test partition. The app does not tune on the test set.")

with p4:
    st.subheader("Periodic symptom / wellness check-in")
    st.write("This is a simple local follow-up journal. It does not feed symptoms into the trained clinical model because the supplied LPD dataset has no symptom columns.")
    log_path = Path("monitoring_log.csv")
    with st.form("monitor_form"):
        check_date = st.date_input("Check-in date")
        fatigue = st.selectbox("Unusual fatigue", ["No","Mild","Moderate","Severe"])
        appetite = st.selectbox("Reduced appetite", ["No","Mild","Moderate","Severe"])
        nausea = st.selectbox("Nausea", ["No","Mild","Moderate","Severe"])
        abdominal = st.selectbox("Abdominal discomfort/swelling", ["No","Mild","Moderate","Severe"])
        jaundice = st.selectbox("Yellowing of skin/eyes", ["No","Yes"])
        notes = st.text_area("Notes (optional)")
        save = st.form_submit_button("Save check-in")
    if save:
        row = pd.DataFrame([{"date":str(check_date),"fatigue":fatigue,"appetite":appetite,"nausea":nausea,
                             "abdominal_discomfort":abdominal,"jaundice":jaundice,"notes":notes}])
        if log_path.exists():
            row.to_csv(log_path, mode="a", header=False, index=False)
        else:
            row.to_csv(log_path, index=False)
        st.success("Check-in saved locally in monitoring_log.csv.")
    if log_path.exists():
        history = pd.read_csv(log_path)
        st.dataframe(history, use_container_width=True)
        st.download_button("Download check-in history", history.to_csv(index=False).encode(), "monitoring_log.csv", "text/csv")
    st.warning("Seek urgent medical care for severe symptoms such as jaundice, confusion, vomiting blood, black stools, or significant abdominal swelling. This journal cannot monitor emergencies.")

st.divider()
st.caption("Do not enter identifiable patient information. This application does not replace professional medical assessment.")
