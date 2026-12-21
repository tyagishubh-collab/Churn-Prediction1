# Telecom Customer Churn Prediction Model

A full-stack machine learning web application that predicts telecom customer churn probability in real time and visualizes key risk drivers through an interactive analytics dashboard.

### Live Demo
**[Launch Live Application](https://churnprediction-drab.vercel.app)**  
*(Note: Hosted on Vercel serverless functions—the first prediction may take a few seconds to warm up.)*

---

## Key Features
* **Real-Time Churn Prediction:** Uses a scikit-learn `RandomForestClassifier` pipeline (with `StandardScaler` and `OneHotEncoder`) served via a Flask REST API (`/predict`).
* **Interactive Analytics Dashboard:**
  * **KPI Cards:** Displays predicted churn probability, risk level (`LOW` / `MEDIUM` / `HIGH`), model confidence score, and estimated annual revenue at risk.
  * **Risk Factor Radar Chart:** Visualizes normalized risk scores across tenure, monthly charges, total charges, service usage, contract type, and support availability using Chart.js.
  * **Feature Contribution Breakdown:** Explains why a specific customer is likely or unlikely to churn with per-feature risk scores.
  * **Customer Journey Funnel:** Dynamically highlights the customer's retention stage (`Active`, `At Risk`, `Likely to Churn`, `Churned`).

---

## Tech Stack
* **Backend & ML:** Python, Flask, Flask-CORS, scikit-learn, Pandas, NumPy
* **Frontend:** HTML5, CSS3 (Glassmorphism UI), Vanilla JavaScript, Chart.js
* **Data Analysis:** Jupyter Notebook (`churn_prediction.ipynb`), Matplotlib, Seaborn
* **Deployment:** Vercel

---

## Project Structure
```text
Churn-Prediction1/
├── app.py                   # Flask backend API & ML pipeline
├── Churn.csv                # Telco Customer Churn dataset (7,043 records)
├── churn_prediction.ipynb   # Exploratory data analysis & model experimentation
├── index.html               # Landing page
├── customer_churn.html      # Customer profile input form & prediction dashboard
├── customer_churn.js        # Frontend API integration & Chart.js rendering
├── customer_churn.css       # Dashboard styling
├── styles.css               # Landing page styling
└── requirements.txt         # Python dependencies
