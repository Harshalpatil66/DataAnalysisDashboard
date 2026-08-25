# 📊 Data Analysis Dashboard

A professional Streamlit-based Data Analysis Dashboard that allows users to upload CSV datasets, explore data, generate visualizations, perform exploratory data analysis, and train machine learning models.

The dashboard is designed as an all-in-one platform for understanding datasets and performing basic predictive analysis without writing code.

---

## 🚀 Features

### 📤 CSV Dataset Upload

- Upload CSV datasets directly from the sidebar
- Automatic dataset loading
- Basic data cleaning
- Empty rows and columns removal
- Column name cleaning
- Dataset status information

### 📋 Dataset Overview

- Number of rows
- Number of columns
- Missing values
- Duplicate rows
- Numerical columns
- Categorical columns
- Dataset preview

### 🔍 Exploratory Data Analysis

- Descriptive statistics
- Missing-value analysis
- Duplicate detection
- Numerical and categorical data analysis
- Correlation analysis
- Automatic dataset insights

### 📈 Data Visualization

The dashboard supports different types of charts for exploring relationships and distributions in the dataset.

Examples include:

- Bar charts
- Line charts
- Histograms
- Scatter plots
- Box plots
- Correlation visualizations

### 🤖 Machine Learning

The Machine Learning module supports:

#### Regression

- Linear Regression
- Decision Tree Regression
- Random Forest Regression

Regression metrics:

- MAE
- RMSE
- R² Score

#### Classification

- Logistic Regression
- Decision Tree Classification
- Random Forest Classification

Classification metrics:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

### 🏆 Model Comparison

Multiple machine learning models can be compared using the same dataset and selected features.

The dashboard identifies the best-performing model based on:

- R² score for regression
- Accuracy for classification

### 🔮 Prediction

After training a model, users can enter new feature values and generate:

- Regression predictions
- Classification predictions

### 📥 Export

Users can download:

- Cleaned/current dataset
- Regression model comparison results
- Classification model comparison results

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Dashboard and user interface |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Scikit-learn | Machine learning |

---

## 📂 Project Structure

```text
DataAnalysisDashboard/
│
├── app.py
│
├── pages/
│   ├── 1_Overview.py
│   ├── 2_EDA.py
│   ├── 3_Visualization.py
│   └── 4_Machine_Learning.py
│
├── data/
│   └── sample_data.csv
│
├── assets/
│   └── ...
│
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE