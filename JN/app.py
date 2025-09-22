import streamlit as st
import pandas as pd
import joblib
from supabase import create_client, Client

# --- Initialize Supabase Connection ---
try:
    url = st.secrets["supabase"]["url"]
    key = st.secrets["supabase"]["key"]
    supabase: Client = create_client(url, key)
except Exception:
    st.error("Could not connect to Supabase. Please check your .streamlit/secrets.toml file.")
    st.stop()

# --- Load Model and Preprocessing Function ---
try:
    model = joblib.load('mental_health_model.pkl')
except FileNotFoundError:
    st.error(
        "Model file ('mental_health_model.pkl') not found. Please ensure the model is saved in the same directory.")
    st.stop()


def preprocess_input(data, mode):
    # This function converts user selections into the numbers the model expects.
    df = pd.DataFrame(data, index=[0])

    # --- Map answers based on the selected mode ---
    if mode == "Working Professional":
        work_interfere_map = {
            "I feel energized and focused": 0,  # Never
            "Some days are less productive than others": 1,  # Rarely
            "I often feel drained or distracted": 2,  # Sometimes
            "It's a constant struggle to stay on task": 3  # Often
        }
        benefits_map = {
            "Yes, I know exactly where to find them": 2,  # Yes
            "I think so, but I'm not sure where": 0,  # Don't know
            "No, I don't believe we have dedicated support": 1  # No
        }
    else:  # Student Mode
        work_interfere_map = {
            "I'm managing my studies well": 0,  # Never
            "It's a bit of a juggle sometimes": 1,  # Rarely
            "I'm feeling the pressure quite a bit": 2,  # Sometimes
            "I feel completely overwhelmed": 3  # Often
        }
        benefits_map = {
            "Yes, the resources are easy to find": 2,  # Yes
            "I think so, but I'm not sure who to ask": 0,  # Don't know
            "No, I don't think there's much available": 1  # No
        }

    df['work_interfere'] = df['work_interfere'].map(work_interfere_map)
    df['benefits'] = df['benefits'].map(benefits_map)
    df['family_history'] = df['family_history'].apply(lambda x: 1 if x == 'Yes' else 0)
    df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0, 'Other': 2})

    # List of all columns the model was originally trained on
    required_columns = [
        'Age', 'Gender', 'self_employed', 'family_history', 'work_interfere',
        'no_employees', 'remote_work', 'tech_company', 'benefits', 'care_options',
        'wellness_program', 'seek_help', 'anonymity', 'leave',
        'mental_health_consequence', 'phys_health_consequence', 'coworkers',
        'supervisor', 'mental_health_interview', 'phys_health_interview',
        'mental_vs_physical', 'obs_consequence'
    ]
    for col in required_columns:
        if col not in df.columns:
            df[col] = 0  # Default other features to 0
    return df[required_columns]


# --- Streamlit App Interface ---
st.set_page_config(layout="centered", page_title="Wellness Reflector")

st.title(' Workplace & Campus Wellness Reflector 💡')
st.markdown("A gentle reflection on your well-being, not a diagnosis.")

# --- Mode Selector ---
mode = st.radio(
    "Who are you?",
    ('Working Professional', 'Student'),
    horizontal=True,
    label_visibility="collapsed"
)

# --- Sidebar for Personal Context (same for both modes) ---
st.sidebar.header('👤 About You')
age = st.sidebar.slider('Age', 16, 75, 25)
gender = st.sidebar.selectbox('Gender', ['Male', 'Female', 'Other'])
family_history = st.sidebar.radio(
    "Mental health journeys can sometimes be shared in families. Are you aware of any close relatives who have explored support for their well-being?",
    ['No', 'Yes']
)

# --- Main Page Questions based on Mode ---
if mode == 'Working Professional':
    st.subheader('Reflecting on Your Work Environment')
    work_interfere = st.selectbox(
        "Which statement best describes your recent professional experience?",
        [
            "I feel energized and focused",
            "Some days are less productive than others",
            "I often feel drained or distracted",
            "It's a constant struggle to stay on task"
        ]
    )
    benefits = st.selectbox(
        "If you needed to find mental wellness support through your company, how confident are you that you could find it?",
        [
            "Yes, I know exactly where to find them",
            "I think so, but I'm not sure where",
            "No, I don't believe we have dedicated support"
        ]
    )

else:  # Student Mode
    st.subheader('Reflecting on Your Student Life')
    st.warning(
        "**Note:** This reflection is based on a model trained with data from working professionals. It is an experimental adaptation for students.")
    work_interfere = st.selectbox(
        "How has your academic workload felt recently?",
        [
            "I'm managing my studies well",
            "It's a bit of a juggle sometimes",
            "I'm feeling the pressure quite a bit",
            "I feel completely overwhelmed"
        ]
    )
    benefits = st.selectbox(
        "How easy would it be for you to find well-being support (like counseling) at your institution?",
        [
            "Yes, the resources are easy to find",
            "I think so, but I'm not sure who to ask",
            "No, I don't think there's much available"
        ]
    )

# --- Prediction Logic ---
if st.button('**See My Reflection**', type="primary"):
    user_input_raw = {
        'Age': age, 'Gender': gender, 'family_history': family_history,
        'work_interfere': work_interfere, 'benefits': benefits
    }

    processed_input = preprocess_input(user_input_raw, mode)
    prediction = model.predict(processed_input)
    prediction_int = int(prediction[0])

    # --- Save anonymous response to Supabase ---
    try:
        data_to_insert = {
            "age": age,
            "gender": gender,
            "family_history": family_history,
            "work_interfere": work_interfere,
            "benefits": benefits,
            "prediction": prediction_int,
            "mode": mode  # Save the selected mode
        }
        supabase.table("user_responses").insert(data_to_insert).execute()
        st.success("Thank you! Your anonymous response has been saved.")
    except Exception as e:
        st.error(f"Error saving response: {e}")

    # --- Display the result to the user ---
    st.subheader('Your Reflection')
    if prediction_int == 1:
        st.success(
            "The reflection suggests that patterns similar to yours often align with individuals who **seek out support** for their well-being. Prioritizing your mental health is a sign of strength.")
    else:
        st.info(
            "The reflection suggests that patterns similar to yours often align with individuals who may not currently be seeking support. Remember, resources are available for everyone, anytime.")

    st.warning(
        "**Disclaimer:** This is a tool for reflection based on data patterns, not a medical diagnosis. Please consult a healthcare professional for personal advice.")

