# 💳 Credit Card Default Risk Prediction System

An end-to-end Machine Learning classification project and interactive **Streamlit** web application designed to evaluate customer creditworthiness and predict whether a credit card client will default on their payment in the following month.

---

## 📌 Project Overview

Banks face significant financial risk when extending credit lines without accurately assessing repayment behavior. Using historical demographic, billing, and repayment data from **30,000 credit card clients**, this project builds, evaluates, and compares **10 machine learning algorithms** to identify high-risk customers and maximize institutional profitability.

### Key Features
* **Automated Data Cleaning & Validation:** Checks data types, handles missing values, removes duplicates, and standardizes undocumented categorical codes.
* **Exploratory Data Analysis (EDA):** Visualizes target distributions, credit limits, age profiles, and repayment delays.
* **Statistical Preprocessing:**
  * **Outlier Treatment:** Winsorization (capping) using the $1.5 \times \text{IQR}$ rule across continuous billing and payment variables.
  * **Skewness Correction:** Applies Yeo-Johnson `PowerTransformer` to normalize skewed distributions ($|\text{skew}| > 0.75$).
  * **Encoding & Scaling:** One-hot encodes categorical attributes (`SEX`, `EDUCATION`, `MARRIAGE`) and standardizes numerical features with `StandardScaler`.
* **Comprehensive Model Benchmarking:** Trains and compares 10 algorithms using Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrices, plus ROC-AUC curve overlays for the top 3 models.
* **Interactive Streamlit Web App:** Real-time risk assessment UI ready for one-click deployment on Streamlit Community Cloud.

---

## 📊 Dataset Summary

The dataset (`Credit_Card_Default.csv`) contains **30,000 records** and **25 variables** covering April 2005 to September 2005:

| Feature Group | Variables | Description |
| :--- | :--- | :--- |
| **Identifier** | `ID` | Unique client ID (dropped prior to modeling) |
| **Demographics** | `LIMIT_BAL`, `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` | Credit limit (NT$), gender, education level, marital status, and age |
| **Repayment History** | `PAY_0`, `PAY_2` – `PAY_6` | Monthly repayment status from Sept 2005 (`PAY_0`) to April 2005 (`PAY_6`) (`-1` = paid duly, `1–9` = months delayed) |
| **Bill Statements** | `BILL_AMT1` – `BILL_AMT6` | Monthly bill statement amounts in NT dollars (Sept to April 2005) |
| **Previous Payments** | `PAY_AMT1` – `PAY_AMT6` | Monthly previous payment amounts in NT dollars (Sept to April 2005) |
| **Target Variable** | `default.payment.next.month` | `1` = Defaulted on next month's payment, `0` = Paid on time |

---

## 🏆 Model Benchmark Results

All models were evaluated on a stratified 80/20 train-test split (`24,000` training samples, `6,000` test samples) and ranked by **ROC-AUC**:

| Rank | Algorithm | Train Acc (%) | Test Acc (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Gradient Boosting** | 82.80 | 81.92 | 66.85 | 36.17 | 46.94 | **0.7766** |
| 2 | **XGBoost** | 83.12 | 81.80 | 65.94 | 36.62 | 47.09 | **0.7755** |
| 3 | **Random Forest** | 85.81 | 81.65 | 66.62 | 34.14 | 45.14 | **0.7729** |
| 4 | **AdaBoost** | 81.95 | 81.67 | 67.17 | 33.46 | 44.67 | **0.7685** |
| 5 | **Decision Tree** | 82.64 | 81.47 | 65.16 | 34.82 | 45.38 | **0.7444** |
| 6 | **Support Vector Machine (SVM)** | 82.66 | 81.65 | 66.82 | 33.84 | 44.92 | **0.7318** |
| 7 | **k-Nearest Neighbors (k-NN)** | 82.57 | 80.47 | 61.65 | 30.90 | 41.16 | **0.7287** |
| 8 | **Naive Bayes** | 76.05 | 74.72 | 44.08 | 53.28 | 48.24 | **0.7211** |
| 9 | **Logistic Regression** | 80.95 | 80.57 | 67.54 | 23.36 | 34.71 | **0.7195** |
| 10 | **Linear Regression (0.5 cutoff)** | 80.15 | 80.13 | 71.70 | 16.80 | 27.23 | **0.7164** |

---

## 📁 Repository Structure

```text
├── app.py                          # Streamlit web application UI for real-time predictions
├── train_pipeline.py               # Full EDA, preprocessing, model training & evaluation script
├── Credit_Card_Default.csv         # Raw dataset
├── credit_default_artifacts.pkl    # Serialized best model + fitted scalers/transformers
├── model_comparison_results.csv    # Exported benchmark table of all 10 algorithms
├── requirements.txt                # Python dependencies for local & Streamlit Cloud execution
└── README.md                       # Project documentation
```

---

## 🚀 Quickstart: Running Locally

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/credit-card-default-prediction.git
cd credit-card-default-prediction
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Training & EDA Pipeline (Optional)
Generates all EDA charts, ROC-AUC plots, `model_comparison_results.csv`, and `credit_default_artifacts.pkl`:
```bash
python train_pipeline.py
```

### 4. Launch the Streamlit Application
```bash
streamlit run app.py
```
The application will open automatically in your browser at `http://localhost:8501`.

---

## ☁️ Deploying on Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, and `Credit_Card_Default.csv` (or `credit_default_artifacts.pkl`) to a public or private GitHub repository.
2. Sign in to [share.streamlit.io](https://share.streamlit.io) with your GitHub account.
3. Click **New app**, select your repository and branch, and set **Main file path** to `app.py`.
4. Click **Deploy** to publish your live interactive prediction app.

---

## 🛠️ Tech Stack
* **Language:** Python 3.9+
* **Data Manipulation & Visualization:** `pandas`, `numpy`, `matplotlib`, `seaborn`
* **Machine Learning:** `scikit-learn`, `xgboost`, `joblib`
* **Web Framework:** `streamlit`