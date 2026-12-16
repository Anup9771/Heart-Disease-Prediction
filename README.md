# ❤️ Heart Disease Risk Predictor

A machine learning web app built with **Streamlit** that predicts the risk of heart disease based on patient health parameters.

---

## 🚀 Live Demo

Run locally using the steps below.

---

## 📁 Project Structure

```
Heart Deases calculate/
├── app.py                  # Main Streamlit app
├── heart.csv               # Dataset (918 patients)
├── knn_heart_model.pkl     # Trained KNN model
├── heart_scaler.pkl        # StandardScaler for input normalization
├── heart_columns.pkl       # Expected feature columns
├── HeartdiseaseFinal.ipynb # Model training notebook
└── README.md               # This file
```

---

## 🧠 Model

- **Algorithm:** K-Nearest Neighbours (KNN)
- **Dataset:** 918 patient records with 11 clinical features
- **Target:** `HeartDisease` (0 = No, 1 = Yes)
- **Preprocessing:** One-hot encoding for categorical features + StandardScaler

---

## 📊 Features Used

| Feature | Description |
|---|---|
| Age | Patient age in years |
| Sex | M = Male, F = Female |
| ChestPainType | ATA / NAP / TA / ASY |
| RestingBP | Resting blood pressure (mm Hg) |
| Cholesterol | Serum cholesterol (mg/dL) |
| FastingBS | Fasting blood sugar > 120 mg/dL (1 = Yes) |
| RestingECG | Normal / ST / LVH |
| MaxHR | Maximum heart rate achieved |
| ExerciseAngina | Exercise-induced angina (Y / N) |
| Oldpeak | ST depression (exercise vs rest) |
| ST_Slope | Up / Flat / Down |

---

## 🖥️ App Tabs

### 🏠 Prediction
- Enter patient details in the sidebar
- Get risk probability with a **gauge chart**
- Compare your values vs **dataset averages**
- See **similar patients** from the dataset
- Get **personalised health tips**
- **Download** a full report as `.txt`

### 📊 Dataset Insights
- KPI cards — total patients, heart disease %, avg age, avg cholesterol
- Age distribution histogram
- Cholesterol box plot
- Chest pain type breakdown
- Max HR vs Age scatter plot
- Sex-wise heart disease comparison
- ST Slope analysis
- Correlation heatmap

### 📜 Prediction History
- Table of all predictions in the current session (colour-coded)
- Summary metrics — total, high risk, low risk count
- Risk % trend line chart
- Download history as `.csv`

### 📖 Medical Glossary
- Simple explanations of every medical term used in the app

---

## ⚙️ Setup & Run

### 1. Clone / Download the project

```bash
git clone <repo-url>
cd "Heart Deases calculate"
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # Mac/Linux
```

### 3. Install dependencies

```bash
pip install streamlit pandas numpy scikit-learn joblib plotly
```

### 4. Run the app

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## 📦 Requirements

```
streamlit
pandas
numpy
scikit-learn
joblib
plotly
```

---

## ⚠️ Disclaimer

This app is for **educational purposes only**.  
It is **not** a substitute for professional medical advice, diagnosis, or treatment.  
Always consult a qualified doctor for any health concerns.

---

## 👨‍💻 Author

**Anup Kumar Goswami**
