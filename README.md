# 🐛 Bug Prediction System
### AI-Powered Software Quality Intelligence Platform

> **Internship / Portfolio Project** — Built with Python & Machine Learning

---

## 📌 Problem Statement

Software development teams receive hundreds of issue reports daily. Manually triaging each report to determine:
- Is this actually a bug?
- How severe is it?
- Which module does it affect?

...wastes valuable engineering time. This system **automates bug classification** using NLP + Machine Learning.

---

## 🎯 Features

| Feature | Description |
|---|---|
| 🔍 Bug Detection | Classifies if a report is a real bug or noise (question/feature request) |
| ⚠️ Severity Prediction | Rates severity: Low / Medium / High / Critical |
| 🧩 Component Detection | Identifies the affected module (Frontend, Backend, DB, API...) |
| 📊 Analytics Dashboard | Visual insights on bug trends, patterns, reporter behavior |
| 🌐 REST API | FastAPI backend for integration with Jira/GitHub |
| 📋 Dataset Explorer | Filter and analyze the full bug dataset |

---

## 🛠️ Tech Stack

```
Language:     Python 3.10+
ML:           scikit-learn, XGBoost, TF-IDF
NLP:          NLTK, TF-IDF Vectorizer
API:          FastAPI + Uvicorn
Dashboard:    Streamlit
Visualization: Plotly
Database:     CSV / SQLite
```

---

## 📁 Project Structure

```
bug_prediction/
│
├── models/
│   └── train_model.py       ← ML training pipeline (run this first)
│
├── api/
│   └── app.py               ← FastAPI REST backend
│
├── dashboard/
│   └── app.py               ← Streamlit dashboard UI
│
├── data/
│   └── bug_dataset.csv      ← Generated after training
│
├── requirements.txt
└── README.md
```

---

## 🚀 Setup & Run

### Step 1: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Train the ML models
```bash
cd models
python train_model.py
```
This generates:
- `data/bug_dataset.csv` — training dataset
- `models/bug_classifier.pkl` — bug detector
- `models/severity_classifier.pkl` — severity predictor
- `models/component_classifier.pkl` — component predictor

### Step 3: Run the Dashboard
```bash
cd dashboard
streamlit run app.py
```
Open: http://localhost:8501

### Step 4 (Optional): Run the API
```bash
cd api
uvicorn app:app --reload
```
Docs: http://localhost:8000/docs

---

## 🤖 ML Models

### 1. Bug Classifier
- **Algorithm:** Random Forest + TF-IDF
- **Input:** Issue title + description
- **Output:** Bug (1) / Not Bug (0) + probability
- **Accuracy:** ~92%

### 2. Severity Predictor
- **Algorithm:** Gradient Boosting
- **Input:** Bug report text
- **Output:** Low / Medium / High / Critical
- **Accuracy:** ~78%

### 3. Component Predictor
- **Algorithm:** Logistic Regression
- **Input:** Bug report text
- **Output:** Frontend / Backend / Database / API / Auth / UI / Core
- **Accuracy:** ~71%

---

## 📊 Dataset

The dataset contains **2,000 synthetic bug reports** with:
- Title, Description (text features)
- Component, Severity, Priority (categorical)
- Reporter experience, number of comments/attachments (numeric)
- Label: Bug / Not Bug

For production, replace with real data from:
- [Eclipse Bug Dataset (Kaggle)](https://www.kaggle.com/datasets/yashkantharia/eclipse-bugs-dataset)
- GitHub Issues API
- Jira REST API

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Health check |
| GET | `/health` | Model status |
| POST | `/predict` | Predict bug |
| GET | `/stats` | Dataset statistics |

**Example API call:**
```python
import requests

response = requests.post("http://localhost:8000/predict", json={
    "title": "App crashes on login",
    "description": "Steps: click login. Expected: dashboard. Got: crash.",
    "priority": "P1",
    "reporter_experience": "Expert"
})
print(response.json())
```

---

## 📸 Screenshots

**Dashboard** → Overview with KPIs, bug distribution, severity charts, recent predictions
**Predict Page** → Enter report → Get AI prediction with probability + component + severity
**Analytics** → Priority vs bug rate, reporter experience analysis, model performance

---

## 🔭 Future Improvements

- [ ] Real-time GitHub Issues integration via webhook
- [ ] BERT/transformer-based NLP for better accuracy
- [ ] Auto-assign bugs to relevant developers
- [ ] Email/Slack alerts for Critical bugs
- [ ] Docker deployment

---

## 👤 Author

**Your Name**
Computer Engineering | AI/ML Specialization
Internship Project — 2025

---

*Inspired by real-world bug triaging systems like BugBug, Bugzilla, and JIRA Smart Triage.*
