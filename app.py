import streamlit as st
import pandas as pd
from inference import load_model, predict_readmission, THRESHOLD


st.set_page_config(
    page_title="Hospital Readmission Prediction",
    page_icon="🏥",
    layout="wide"
)

@st.cache_resource # Caching allows Streamlit to reuse the loaded model across subsequent reruns.
def get_model():
    return load_model()

model = get_model()

st.title("Hospital Readmission Prediction")

st.write(
    "Predicting 30-day hospital readmission "
    "among patients with diabetes at the point of discharge."
)

st.info(
    "This application is an educational proof of concept "
    "and is not a clinically validated decision-making tool. "
    "Use fictional patient information only."
)

# Helper
with st.sidebar:

    st.header("About the Application")

    st.write(
        "An educational machine learning application "
        "for predicting 30-day hospital readmission "
        "among patients with diabetes at the point of discharge."
    )

    st.divider()
    st.subheader("Model Information")

    st.markdown("""
    - **Model:** Logistic Regression
    - **Regularisation:** L1
    - **C:** 1
    - **Input features:** 16
    - **Classification threshold:** 10%
    """)

    st.divider()
    st.subheader("Dataset")

    st.write("UCI Diabetes 130-US Hospitals (1999–2008).")

    st.divider()
    st.subheader("Limitations")

    st.markdown("""
    - Developed using historical hospital encounter data.
    - Limited predictive performance.
    - Not externally or clinically validated.
    - Potential demographic and dataset biases.
    - Not intended for clinical decision-making.
    """)

# With places interface components inside a particular container
with st.form("patient_form"): # Groups inputs into a single submission, rather than triggering a rerun whenever an input changes.

    st.subheader("Patient and Encounter Information") # Create a section heading.

    col1, col2 = st.columns(2) # Divide the interface into two columns.

    with col1:
        race = st.selectbox( # 	Create a dropdown menu and returns the selected value.
            "Race",
            ["AfricanAmerican", "Asian", "Caucasian",
             "Hispanic", "Others"],
             format_func=lambda x: {
                "AfricanAmerican": "African American"
            }.get(x, x)
        )

        age_clean = st.selectbox(
            "Age group",
            ["Below 30", "30-59", "60 and above"],
            format_func=lambda x: {
                "Below 30": "Below 30 years",
                "30-59": "30–59 years",
                "60 and above": "60 years and above"
            }[x]
        )

        pri_diag = st.selectbox(
            "Primary diagnosis",
            ["Circulatory", "Diabetes", "Digestive",
             "Genitourinary", "Injury", "Musculoskeletal",
             "Neoplasms", "Others", "Respiratory"],
             help = 'Primary diagnosis group associated with the current hospital encounter.'
        )

    with col2:
        change = st.selectbox(
            "Change in diabetes medication",
            ['Ch', 'No'],
            format_func=lambda x: {
                "Ch": "Changed",
                "No": "No change"
            }[x]
        )

        admission_source_clean = st.selectbox(
            "Admission source",
            ["Emergency Room", "Physician/Clinic Referral",
             "Others"]
        )

        discharge_clean = st.selectbox(
            "Discharge disposition",
            ["Discharged to home", "Others"]
        )

    
    st.divider() # Next section
    st.subheader("Hospitalisation Information",
                 help="""
    All inputs refer to values recorded for the current hospital stay.
    """)

    col1, col2 = st.columns(2)

    with col1:
        num_lab_procedures = st.number_input(
            "Number of laboratory procedures",
            min_value=0,
            value=45,
            step=1
        )

        num_procedures = st.number_input(
            "Number of procedures",
            min_value=0,
            value=2,
            step=1
        )

    with col2:
        number_diagnoses = st.number_input(
            "Number of diagnoses",
            min_value=0,
            value=7,
            step=1
        )

        num_medications = st.number_input(
            "Number of medications",
            min_value=0,
            value=15,
            step=1
        )

    st.divider()
    st.subheader("Previous Healthcare Utilisation",
                 help = """ All values refer to cumulative number of occurences in each setting """)

    col1, col2, col3 = st.columns(3)

    with col1:
        number_outpatient = st.number_input(
            "Previous outpatient visits",
            min_value=0,
            value=0,
            step=1
        )

    with col2:
        number_inpatient = st.number_input(
            "Previous inpatient visits",
            min_value=0,
            value=0,
            step=1
        )

    with col3:
        number_emergency = st.number_input(
            "Previous emergency visits",
            min_value=0,
            value=0,
            step=1
        )

    submitted = st.form_submit_button("Predict Readmission") # Submits the form and returns True upon submission.

if submitted:

    # Construct patient DataFrame
    patient = pd.DataFrame([{
        "race": race,
        "age_clean": age_clean,
        "pri_diag": pri_diag,
        "change": change,
        "discharge_clean": discharge_clean,
        "admission_source_clean": admission_source_clean,
        "num_lab_procedures": num_lab_procedures,
        "num_procedures": num_procedures,
        "number_diagnoses": number_diagnoses,
        "num_medications": num_medications,
        "number_outpatient": number_outpatient,
        "number_inpatient": number_inpatient,
        "number_emergency": number_emergency
    }])

    # Generate prediction
    probability, prediction = predict_readmission(model, patient)

    # Display preliminary results
    st.divider()
    st.subheader("Prediction Results")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Predicted Readmission Probability",
            f"{probability:.2%}"
        )

    with col2:
        st.metric(
            "Classification Threshold",
            f"{THRESHOLD:.0%}"
        )

    with col3:
        st.metric(
            "Model Classification",
            "Flagged" if prediction == 1 else "Not Flagged"
        )

    if prediction == 1:
        st.warning(
            "The predicted probability meets or exceeds "
            "the model's classification threshold."
        )
    else:
        st.info(
            "The predicted probability is below "
            "the model's classification threshold."
        )

    st.caption(
        "This prediction is for educational purposes only "
        "and should not inform clinical decisions."
    )