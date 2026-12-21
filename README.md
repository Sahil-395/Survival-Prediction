# ❤️ Heart Failure Survival Prediction System

An educational Machine Learning project that analyzes clinical records and predicts the model-estimated probability of a recorded death event outcome using historical heart failure data.

## 📌 Project Overview

The Heart Failure Survival Prediction System is a Machine Learning application built using Python and Streamlit.

It uses the UCI Heart Failure Clinical Records dataset to train and evaluate multiple classification models.

The project includes data exploration, preprocessing, model training, performance evaluation, and an interactive web application.

## ✨ Key Features

- Exploratory Data Analysis (EDA)
- Data preprocessing and cleaning
- Multiple Machine Learning classification models
- Model comparison using evaluation metrics
- Automatic best-model selection
- Interactive Streamlit application
- Prediction score visualization

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib
- Jupyter Notebook

## 📊 Dataset Information

**Dataset:** Heart Failure Clinical Records

**Source:** UCI Machine Learning Repository

- Total Records: 299
- Original Features: 13
- Target Variable: DEATH_EVENT
- Model Input Features: 11

The `time` column is excluded from model training because it represents the follow-up period.

## 🤖 Machine Learning Models

Three classification algorithms are evaluated:

1. Random Forest Classifier
2. Logistic Regression
3. Decision Tree Classifier

Model evaluation includes:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC

The selected model is based on mean cross-validation F1-score for class 1.

## 📁 Project Structure

```text
Survival-Prediction/
│
├── data/
│   └── heart_failure_clinical_records_dataset.csv
│
├── app.py
├── best_model.joblib
├── requirements.txt
├── survival_prediction.ipynb
└── README.md
```

## ⚙️ Installation Guide

### Step 1: Clone Repository

```bash
git clone https://github.com/Sahil-395/Survival-Prediction.git
```

### Step 2: Open Project Folder

```bash
cd Survival-Prediction
```

### Step 3: Create Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate Environment

Windows:

```bash
.venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

## 🚀 Run the Project

### Run Jupyter Notebook

```bash
jupyter notebook
```

Open `survival_prediction.ipynb` and execute all cells to train and evaluate the models.

### Run Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

## ⚠️ Important Medical Disclaimer

This project is developed strictly for educational and academic purposes.

It is not a medical diagnosis tool or a clinically validated prediction system. Its outputs must not be used for healthcare or treatment decisions.

The displayed score represents a model estimate based on historical records, not an individual's actual survival probability.

## 👨‍💻 Developer

**Sahil Kumar**

GitHub: https://github.com/Sahil-395
