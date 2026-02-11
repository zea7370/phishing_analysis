from flask import Flask, render_template, request, send_from_directory
import pickle
import pandas as pd
import os

app = Flask(__name__)

# ===========================
# Load model and dataset
# ===========================
with open('phishing_model.pkl', 'rb') as f:
    model = pickle.load(f)

df = pd.read_csv('phishing_urls_dataset.csv')

# 100-sample demo database
legit_indices = df[df['label'] == 0].head(50).index.tolist()
phish_indices = df[df['label'] == 1].head(50).index.tolist()

URL_DB = {}
for i in range(50):
    URL_DB[f"https://safe-site-{i + 1}.com"] = legit_indices[i]
    URL_DB[f"http://danger-link-{i + 1}.net/login"] = phish_indices[i]

# ===========================
# Threat keywords
# ===========================
attack_keywords = {
    "Phishing": ["login", "verify", "secure", "update", "bit.ly", "http://"],
    "Malware": ["download", ".exe", ".bat", "trojan", "malware"],
    "Suspicious Access": ["admin", "root", "unauthorized", "access", "config"]
}

# ===========================
# Metrics Data
# ===========================
METRICS_DIR = os.getcwd()
CONF_MATRIX_IMG = "confusion_matrix.png"
ROC_IMG = "roc_curve.png"
FEATURE_IMG = "feature_importance.png"

metrics = {
    "Training Accuracy": "99%",
    "Testing Accuracy": "91%",
    "Precision": "91%",
    "Recall": "91%",
    "False Positive Rate": "9%"
}

# ===========================
# Home
# ===========================
@app.route('/')
def home():
    return render_template('index.html', url_list=list(URL_DB.keys()))

# ===========================
# Prediction
# ===========================
@app.route('/predict', methods=['POST'])
def predict():
    user_input = request.form.get('url_input').strip()
    attack_detected = "None"

    if user_input in URL_DB:
        idx = URL_DB[user_input]
        features = df.iloc[idx].drop('label').values.reshape(1, -1)
        prediction = model.predict(features)[0]
        attack_detected = "Phishing" if prediction == 1 else "Legitimate"
    else:
        prediction = 0
        for threat, keywords in attack_keywords.items():
            if any(k.lower() in user_input.lower() for k in keywords):
                attack_detected = threat
                prediction = 1
                break
        if prediction == 0:
            attack_detected = "Legitimate"

    result = f"MALICIOUS ({attack_detected})" if prediction == 1 else "LEGITIMATE (Safe)"

    # THIS controls color
    status = "danger" if prediction == 1 else "success"

    return render_template(
        'index.html',
        url_list=list(URL_DB.keys()),
        prediction_text=result,
        status=status,
        selected_url=user_input
    )

# ===========================
# Metrics Page
# ===========================
@app.route('/metrics')
def metrics_page():
    return render_template(
        'metrics.html',
        metrics=metrics,
        confusion_img=CONF_MATRIX_IMG,
        roc_img=ROC_IMG,
        feature_img=FEATURE_IMG
    )

# ===========================
# Serve Plots
# ===========================
@app.route('/plots/<filename>')
def plots(filename):
    return send_from_directory(METRICS_DIR, filename)

# ===========================
# Run
# ===========================
if __name__ == "__main__":
    app.run(debug=True)
