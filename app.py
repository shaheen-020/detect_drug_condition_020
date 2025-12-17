import streamlit as st
import pandas as pd
import time
import joblib
import os
from nlp_utils import preprocess_text

# Initialize session state
if 'input_sms' not in st.session_state:
    st.session_state.input_sms = ""
if 'detected_drugs' not in st.session_state:
    st.session_state.detected_drugs = []
if 'predicted_condition' not in st.session_state:
    st.session_state.predicted_condition = None
if 'detection_done' not in st.session_state:
    st.session_state.detection_done = False

# Custom CSS for beautiful styling
st.markdown("""
<style>
    .main-header{
        font-size: 3rem;
        color: #5D0EC0;
        text-align: center;
        font-weight: bold;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .input-section {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
        margin-bottom: 2rem;
    }
    .result-section {
        background: transparent;
        padding: 1rem;
        border-radius: 15px;
        animation: fadeIn 1s ease-in;
    }
    .drug-list {
        background: rgba(255,255,255,0.9);
        padding: 1rem;
        border-radius: 10px;
        margin-top: 1rem;
    }
    .drug-item {
        font-size: 1.2rem;
        color: #333;
        margin-bottom: 0.5rem;
        padding: 0.5rem;
        background: #fff;
        border-radius: 8px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        transition: transform 0.2s;
    }
    .drug-item:hover {
        transform: translateY(-2px);
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .stButton>button {
        background: linear-gradient(45deg, #667eea, #764ba2);
        color: white !important;
        border: none;
        padding: 12px 30px;
        border-radius: 25px;
        font-size: 1.1rem;
        font-weight: bold;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0,0,0,0.3);
    }
    .stTextArea>textarea {
        border-radius: 10px;
        border: 2px solid #ddd;
        padding: 1rem;
        font-size: 1.1rem;
    }
    .prediction-box {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #5D0EC0;
        margin-top: 20px;
    }
</style>
""", unsafe_allow_html=True)

# Load resources
@st.cache_resource
def load_resources():
    df_drugs = pd.read_csv('Drug.csv')
    # Preprocess drug names for better matching
    drugs = set(df_drugs['Drug'].dropna().apply(lambda x: preprocess_text(x)).unique())
    
    model = None
    if os.path.exists('drug_condition_model.pkl'):
        model = joblib.load('drug_condition_model.pkl')
    
    return drugs, model, df_drugs

drugs, model, df_drugs = load_resources()

# Function to detect drugs in text
def detect_drugs(text):
    if pd.isna(text):
        return []
    # Preprocess the input text using our NLP pipeline
    processed_text = preprocess_text(text)
    
    # Simple matching on processed tokens
    found_drugs = []
    # Check for each drug (this could be optimized, but works for demo)
    for drug in drugs:
        if drug in processed_text: # Using 'in' for substring/token match
             # We might want to map back to original names, but for now display the processed one or find a way to map back.
             # Better: keep a map of processed -> original
             found_drugs.append(drug)
             
    return found_drugs

# Map processed names back to display names
# Create a mapping dictionary
drug_map = {}
for drug in df_drugs['Drug'].dropna().unique():
    processed = preprocess_text(drug)
    drug_map[processed] = drug

# Beautiful header
st.markdown('<h1 class="main-header">💊 Drug & Condition AI Detection</h1>', unsafe_allow_html=True)
st.markdown("🔍 Enter any message to detect drug mentions and predict medical conditions using NLP!")

# Input section (conditional display)
if not st.session_state.detection_done:
    st.subheader("📝 Enter Your Message")
    input_sms = st.text_area("Type your message here...", height=100, placeholder="Typing here...")
    
    col1, col2, col3 = st.columns([1,2,1])
    with col2:
        detect_button = st.button('🔍 Analyze Text', use_container_width=True)
        
    if detect_button and input_sms:
        st.session_state.input_sms = input_sms
        st.session_state.detection_done = True
        st.rerun()
else:
    # Centered button for re-detection
    col1, col2, col3 = st.columns([1,2,1])
    with col2:
        detect_button = st.button('🔍 Analyze Again', use_container_width=True)
    
    if detect_button:
        st.session_state.detection_done = False
        st.session_state.detected_drugs = []
        st.session_state.predicted_condition = None
        st.rerun()

# Detection logic
if st.session_state.detection_done and st.session_state.input_sms:
    with st.spinner('🔬 Running NLP Pipeline & Model...'):
        time.sleep(1)  # Animation delay
        
        # 1. Preprocessing
        raw_text = st.session_state.input_sms
        processed_text = preprocess_text(raw_text)
        
        # 2. Drug Detection
        # Match processed tokens
        detected_processed_drugs = [d for d in drugs if d in processed_text.split()] # Strict word matching
        
        # Map back to original names
        detected_drugs = [drug_map.get(d, d) for d in detected_processed_drugs]
        st.session_state.detected_drugs = detected_drugs
        
        # 3. Condition Prediction
        if model:
            prediction = model.predict([processed_text])[0]
            st.session_state.predicted_condition = prediction
        
        # Display Results
        st.markdown('<div class="result-section">', unsafe_allow_html=True)
        
        # Condition Result
        if st.session_state.predicted_condition:
            st.markdown(f"""
            <div class="prediction-box">
                <h3 style="color: #5D0EC0;">🏥 AI Predicted Condition:</h3>
                <h2 style="color: #5D0EC0;">{st.session_state.predicted_condition.title()}</h2>
                <p style="color: #5D0EC0;">Based on your symptoms described in:  "{raw_text}"</p>
            </div>
            """, unsafe_allow_html=True)

        
            
        if detected_drugs:
            st.success(f"✅ Found {len(detected_drugs)} drug mention(s)!")
            st.subheader("💡 Detected Drugs:")
            
            st.markdown('<div class="drug-list">', unsafe_allow_html=True)
            for i, drug in enumerate(detected_drugs, 1):
                st.markdown(f'<div class="drug-item">🔹 {i}. {drug}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
        else:
            st.info("ℹ️ No specific drug names detected in your message.")
        
        st.markdown('</div>', unsafe_allow_html=True)

       
# Footer
st.markdown("---")
st.markdown("📊 **Database:** 470+ drugs loaded | **Model:** Naive Bayes Classifier")
st.markdown("⚡ **Powered by:** Streamlit, NLTK & Scikit-learn")


