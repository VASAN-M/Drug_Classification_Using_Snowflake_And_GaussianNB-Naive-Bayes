# Drug Classification using Naive Bayes (Snowflake Data)

This project implements a **multiclass drug classification model**
using **Gaussian Naive Bayes**. The data is retrieved from a **Snowflake
data warehouse**, preprocessed with encoding techniques, and evaluated
using multiple classification metrics.

---

## Overview

The objective of this project is to predict the type of drug (`DRUG`)
based on patient-related features. The workflow demonstrates an
end-to-end machine learning pipeline including data extraction from
Snowflake, feature engineering, model training, and robust evaluation.

---

## Data Source
- Platform: Snowflake
- Database: User-defined Snowflake database
- Schema: PUBLIC
- Table: User-defined table
- Target column: `DRUG` (categorical, multiclass)

**Security Notice**  
Snowflake credentials must **never** be hardcoded in public repositories.
Use environment variables or secure credential management tools in
real-world deployments.

---

## Workflow

### 1. Data Extraction
- Connected to Snowflake using `snowflake-connector-python`
- Queried the specified table and loaded data into a pandas DataFrame
- Closed the database connection after retrieval

---

### 2. Data Exploration
- Inspected dataset structure and data types
- Analyzed value distributions for each column
- Generated descriptive statistics
- Verified data consistency

---

### 3. Feature and Target Preparation
- Separated features (`X`) and target (`y`)
- Encoded target variable (`DRUG`) using `LabelEncoder`
- Identified:
  - Categorical features
  - Numerical features

---

### 4. Feature Engineering
- Applied **One-Hot Encoding** to categorical features
- Preserved numerical features without scaling (suitable for Naive Bayes)
- Combined encoded categorical features with numerical features into a
  single transformed dataset

---

### 5. Train–Test Split
- Split data into training and testing sets
- 80% training, 20% testing
- Stratified split to maintain class balance
- Fixed random state for reproducibility

---

### 6. Model Training
- Algorithm: **Gaussian Naive Bayes**
- Trained the model on the transformed feature set
- Generated predictions on the test data

---

### 7. Model Evaluation
The model is evaluated using multiple metrics:
- Accuracy
- Confusion Matrix
- Classification Report (Precision, Recall, F1-score)
- Matthews Correlation Coefficient (MCC)
- ROC-AUC Score (One-vs-Rest, Macro Average)
- Balanced Accuracy Score

These metrics provide a comprehensive assessment of performance,
especially for multiclass and imbalanced data.

---

## Libraries Used
- pandas
- numpy
- scikit-learn
- snowflake-connector-python

---

## How to Run

### 1. Install Dependencies
```bash
pip install pandas numpy scikit-learn snowflake-connector-python
