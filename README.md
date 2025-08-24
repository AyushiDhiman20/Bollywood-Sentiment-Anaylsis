🎬 Bollywood Sentiment Analysis

A Python + Streamlit project to classify Bollywood movie reviews as Positive or Negative using NLP (TF‑IDF + Logistic Regression). Supports Hindi, English, and Hinglish reviews.

🔹 Project Overview

This project builds a Natural Language Processing (NLP) pipeline to analyze Bollywood movie reviews. It includes:

*Data preprocessing and labeling
*TF‑IDF feature extraction
*Logistic Regression classifier
*Evaluation metrics (Classification Report & Confusion Matrix)
*Streamlit web app for live review sentiment analysis


📂 Project Structure

bollywood-sentiment/
├─ app.py                # Streamlit web app
├─ requirements.txt      # Python dependencies
├─ .gitignore
├─ data/
│  └─ bollywood_reviews.csv
├─ models/               # Trained model saved here
├─ reports/              # Classification report & confusion matrix
└─ src/
   ├─ train.py           # Training script
   └─ predict.py         # Command-line prediction script


🛠 Prerequisites

*Python 3.9+
*Git (optional for GitHub)
*VS Code recommended
*Recommended: Virtual environment (venv) for dependencies

⚡ Installation

1. Clone the repo:

git clone <your-repo-url>
cd bollywood-sentiment

2. Create & activate virtual environment:

# Windows
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate

3. Install dependencies:

pip install -r requirements.txt


📝 Dataset

*File: data/bollywood_reviews.cs
*Columns: review (text), sentiment (positive / negative)
*Add more reviews anytime to improve model accuracy.


🚀 Usage
1) Train the model
python src/train.py


Saves trained pipeline in models/sentiment_pipeline.joblib

Generates metrics in reports/ folder

2) Command-line prediction
python src/predict.py "Pathaan full-on dhamaka!"


3) Run Streamlit Web App
streamlit run app.py






