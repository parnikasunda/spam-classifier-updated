import streamlit as st
import joblib
import re
import nltk

# Download stopwords
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords

# Page config
st.set_page_config(
    page_title="Spam Classifier",
    page_icon="📧",
    layout="centered"
)

# Load model (cached)
@st.cache_resource
def load_model():
    model = joblib.load('model.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
    return model, vectorizer

model, vectorizer = load_model()
stop_words = set(stopwords.words('english'))

# Preprocessing function
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = ' '.join(w for w in text.split() if w not in stop_words)
    return text

# Prediction function
def predict(text):
    cleaned = preprocess(text)
    vectorized = vectorizer.transform([cleaned])
    pred = model.predict(vectorized)[0]

    # Confidence (SVM workaround)
    score = model.decision_function(vectorized)[0]
    spam_conf = round(min(max((score + 2) / 4 * 100, 0), 100), 2)
    ham_conf = round(100 - spam_conf, 2)

    return pred, ham_conf, spam_conf

# ───────────── UI START ───────────── #

# Title
st.markdown("<h1 style='text-align: center;'>📧 Spam Email Classifier</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: gray;'>Check whether a message is spam or not using Machine Learning</p>", unsafe_allow_html=True)

st.divider()

# Example buttons
st.markdown("### 💡 Try Sample Messages")

col1, col2 = st.columns(2)

spam_example = "Congratulations! You've won a $1,000 Walmart gift card. Click here NOW to claim!"
ham_example  = "Hey, are we still on for lunch tomorrow? Let me know what time works."

with col1:
    if st.button("🚨 Spam Example", use_container_width=True):
        st.session_state['input_text'] = spam_example

with col2:
    if st.button("✅ Normal Message", use_container_width=True):
        st.session_state['input_text'] = ham_example

# Input box
st.markdown("### ✍️ Enter Message")
input_text = st.text_area(
    "",
    value=st.session_state.get('input_text', ''),
    height=150,
    placeholder="Type or paste your message here..."
)

# Classify button
st.markdown("")
if st.button("🔍 Classify Message", use_container_width=True):
    
    if not input_text.strip():
        st.warning("⚠️ Please enter a message first.")
    
    else:
        pred, ham_conf, spam_conf = predict(input_text)

        st.divider()

        # Result display
        if pred == 1:
            st.markdown(
                f"<h2 style='color:red; text-align:center;'>🚨 SPAM Detected</h2>",
                unsafe_allow_html=True
            )
            st.markdown(
                f"<p style='text-align:center;'>Confidence: <b>{spam_conf}%</b></p>",
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"<h2 style='color:green; text-align:center;'>✅ Not Spam</h2>",
                unsafe_allow_html=True
            )
            st.markdown(
                f"<p style='text-align:center;'>Confidence: <b>{ham_conf}%</b></p>",
                unsafe_allow_html=True
            )

        st.divider()

        # Confidence section
        st.markdown("### 📊 Confidence Breakdown")

        c1, c2 = st.columns(2)

        with c1:
            st.metric("Ham", f"{ham_conf}%")

        with c2:
            st.metric("Spam", f"{spam_conf}%")

        # Progress bar (spam intensity)
        st.progress(spam_conf / 100)

# Footer
st.divider()
st.markdown(
    "<p style='text-align:center; color: gray;'>Built using SVM + TF-IDF | UCI SMS Spam Dataset</p>",
    unsafe_allow_html=True
)