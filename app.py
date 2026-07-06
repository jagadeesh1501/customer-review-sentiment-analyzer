
import streamlit as st
import joblib
from utils import clean_text
 
# ----------------------------------------------------------------
# Page config
# ----------------------------------------------------------------
st.set_page_config(
    page_title="Customer Review Sentiment Analyzer",
    page_icon="🛍️",
    layout="centered",
)
 
# ----------------------------------------------------------------
# Load model + vectorizer (cached so it only loads once per session)
# ----------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("model/sentiment_model.pkl")
    vectorizer = joblib.load("model/tfidf_vectorizer.pkl")
    return model, vectorizer
 
model, vectorizer = load_artifacts()
 
# ----------------------------------------------------------------
# UI
# ----------------------------------------------------------------
st.title("🛍️ Customer Review Sentiment Analyzer")
st.write(
    "Paste a customer review below and get an instant sentiment prediction "
    "(Positive / Neutral / Negative)."
)
 
review_text = st.text_area(
    "Customer Review",
    height=150,
    placeholder="e.g. The delivery was late and the packaging was damaged...",
)
 
if st.button("Analyze Sentiment", type="primary"):
    if not review_text.strip():
        st.warning("Please enter a review first.")
    else:
        cleaned = clean_text(review_text)
        vec = vectorizer.transform([cleaned])
        prediction = model.predict(vec)[0]
 
        # Try to get prediction probabilities if the model supports it
        try:
            proba = model.predict_proba(vec)[0]
            classes = model.classes_
            proba_dict = dict(zip(classes, proba))
        except AttributeError:
            proba_dict = None
 
        # Display result with color coding
        color_map = {"Positive": "green", "Neutral": "orange", "Negative": "red"}
        st.markdown(
            f"### Predicted Sentiment: :{color_map.get(prediction, 'blue')}[{prediction}]"
        )
 
        if proba_dict:
            st.write("Confidence breakdown:")
            st.bar_chart(proba_dict)
 
st.divider()
st.caption(
    "Model: Multinomial Naive Bayes | Vectorizer: TF-IDF (unigrams + bigrams) | "
    "Trained on Amazon Fine Food Reviews"
)