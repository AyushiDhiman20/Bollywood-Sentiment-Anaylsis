import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------
# Paths
# ----------------------------
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(ROOT, "data", "bollywood_reviews.csv")
MODEL_DIR = os.path.join(ROOT, "models")
REPORT_DIR = os.path.join(ROOT, "reports")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# ----------------------------
# 1) Load & Clean Data
# ----------------------------
df = pd.read_csv(DATA_PATH)

# Expecting "review" and "sentiment" columns
df['label'] = df['sentiment'].map({'positive': 1, 'negative': 0})

# Drop rows with missing reviews or labels
df = df.dropna(subset=['review', 'label']).reset_index(drop=True)

# ----------------------------
# 2) Train-Test Split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df['review'],
    df['label'],
    test_size=0.2,
    random_state=42,
    stratify=df['label']
)

# ----------------------------
# 3) Pipeline (TF-IDF + Logistic Regression)
# ----------------------------
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=10000, stop_words='english')),
    ("clf", LogisticRegression(max_iter=300))
])

# ----------------------------
# 4) Train Model
# ----------------------------
pipeline.fit(X_train, y_train)

# ----------------------------
# 5) Evaluate
# ----------------------------
y_pred = pipeline.predict(X_test)
report = classification_report(y_test, y_pred, target_names=["negative", "positive"])
print("\nClassification Report:\n", report)

# ----------------------------
# 6) Save Artifacts
# ----------------------------
# Save model
model_path = os.path.join(MODEL_DIR, "sentiment_pipeline.joblib")
joblib.dump(pipeline, model_path)

# Save text report
report_path = os.path.join(REPORT_DIR, "classification_report.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write(report)

# Save confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d",
            xticklabels=["negative", "positive"],
            yticklabels=["negative", "positive"])
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "confusion_matrix.png"))

print(f"\n✅ Model saved to: {model_path}")
print(f"✅ Report saved to: {report_path}")
