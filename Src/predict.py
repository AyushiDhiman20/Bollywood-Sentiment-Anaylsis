import os
import sys
import joblib


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(ROOT, "models", "sentiment_pipeline.joblib")


if not os.path.exists(MODEL_PATH):
raise FileNotFoundError("Model not found. Run `python src/train.py` first.")


pipe = joblib.load(MODEL_PATH)


text = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Enter a Bollywood review > ").strip()


pred = pipe.predict([text])[0]
label = "Positive" if pred == 1 else "Negative"


# Confidence if available
if hasattr(pipe.named_steps['clf'], 'predict_proba'):
conf = pipe.predict_proba([text])[0][1]
print(f"Sentiment: {label} | confidence={conf:.3f}")
else:
print(f"Sentiment: {label}")