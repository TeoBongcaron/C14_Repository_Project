from flask import Flask, request, jsonify
from joblib import load
import re

app = Flask(__name__)

vectorizer = load("vectorizer.joblib")
clf = load("classifier.joblib")

URL_PATTERN = re.compile(r'https?://\S+|www\.\S+')
MENTION_PATTERN = re.compile(r'@\w+')
SPECIAL_PATTERN = re.compile(r'[^A-Za-z0-9\s]')

def clean_tweet(text):
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    text = URL_PATTERN.sub('', text)
    text = MENTION_PATTERN.sub('', text)
    text = SPECIAL_PATTERN.sub(' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "")
    cleaned = clean_tweet(text)
    X = vectorizer.transform([cleaned])
    y_pred = clf.predict(X)[0]
    label_map = {-1: "negative", 0: "neutral", 1: "positive"}
    return jsonify({"input": text, "prediction": label_map.get(y_pred, "unknown")})

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)

