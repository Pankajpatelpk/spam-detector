import streamlit as st
import pickle

# Load model
model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Page config
st.set_page_config(page_title="Spam Detector", page_icon="📩", layout="centered")

# Custom CSS
st.markdown("""
    <style>
    .main {
        background-color: #0f172a;
        color: white;
    }
    .stTextInput>div>div>input {
        background-color: #1e293b;
        color: white;
    }
    .result-box {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 22px;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.title("📩 Spam Message Detector")
st.write("Enter your message below 👇")

# Input
text = st.text_area("✍️ Type your message here")

# Predict
if st.button("🔍 Detect Spam"):
    if text.strip() == "":
        st.warning("⚠️ Please enter a message")
    else:
        vec = vectorizer.transform([text])
        pred = model.predict(vec)[0]
        prob = model.predict_proba(vec)[0][1]

        if pred == 1:
            st.markdown(f"""
            <div class="result-box" style="background-color:#7f1d1d;">
                🚨 SPAM DETECTED <br><br>
                Confidence: {prob*100:.2f}%
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-box" style="background-color:#14532d;">
                ✅ NOT SPAM <br><br>
                Confidence: {(1-prob)*100:.2f}%
            </div>
            """, unsafe_allow_html=True)