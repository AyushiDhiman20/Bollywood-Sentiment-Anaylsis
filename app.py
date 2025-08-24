import os
import joblib
import streamlit as st

st.set_page_config(page_title="Bollywood Sentiment", page_icon="🎬")

MODEL_PATH = os.path.join("models", "sentiment_pipeline.joblib")


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error("Model missing. Run `python src/train.py` first.")
        st.stop()
    return joblib.load(MODEL_PATH)


st.title("🎬 Bollywood Movie Sentiment Analysis")
st.write("Type a Hindi/English/Hinglish review to get Positive/Negative.")


pipe = load_model()

txt = st.text_area("Your review:", height=160, placeholder="Pathaan full-on dhamaka!")

if st.button("Analyze"):
    if not txt.strip():
        st.warning("Please enter a review.")
    else:
        pred = pipe.predict([txt])[0]
        label = "Positive ✅" if pred == 1 else "Negative ❌"
        st.subheader(label)

        if hasattr(pipe.named_steps['clf'], 'predict_proba'):
            st.caption(f"Confidence: {pipe.predict_proba([txt])[0][1]:.3f}")

st.info("Try words like 'paisa vasool', 'bakwaas', etc.")
