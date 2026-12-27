# AI-Powered Customer Churn Prediction and Analytics Platform

## 📌 Project Overview

The AI-Powered Customer Churn Prediction and Analytics Platform is a Machine Learning-based web application that predicts whether a telecom customer is likely to leave a service.

It also provides an interactive dashboard to analyze customer churn patterns and support customer retention decisions.

## 🎯 Objectives

- Predict customer churn using Machine Learning.
- Analyze customer behavior and subscription patterns.
- Visualize customer churn statistics.
- Provide an interactive customer prediction system.

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- Gradio
- Plotly
- Google Colab

## 📂 Dataset

**Dataset:** Telco Customer Churn

The original dataset contains 7,043 customer records.

After removing rows with missing TotalCharges values, 7,032 records were used in the analytics dashboard.

## 🤖 Machine Learning Models

Two Logistic Regression models were evaluated:

| Model | Accuracy | Churn Recall |
|---|---:|---:|
| Logistic Regression | 80.38% | 57% |
| Balanced Logistic Regression | 72.63% | 80% |

The Balanced Logistic Regression model was selected for the prediction application to improve the detection of customers likely to churn.

## ✨ Key Features

1. Customer Churn Prediction
2. Churn Score Display
3. Customer Analytics Dashboard
4. Churn Distribution Visualization
5. Contract-wise Churn Analysis
6. Monthly Charges Analysis

## 📊 Dashboard Statistics

- Total Customers: 7,032
- Churned Customers: 1,869
- Retained Customers: 5,163
- Churn Rate: 26.58%

## 📁 Project Structure

- Customer_Churn_Prediction.ipynb
- churn_model.pkl
- feature_columns.pkl
- Telco-Customer-Churn.csv
- requirements.txt
- README.md

## 🚀 How to Run

1. Open the Jupyter notebook using Google Colab.
2. Upload the dataset and saved model files.
3. Install the required Python libraries.
4. Execute the notebook cells in order.
5. Launch the Gradio application.
6. Open the generated application link.

## 🔮 Future Enhancements

- Advanced Machine Learning algorithms.
- Improved dashboard visualizations.
- Customer segmentation.
- Permanent website deployment.
- Downloadable analytics reports.

## 👩‍💻 Project Purpose

This project demonstrates the application of Machine Learning and Data Analytics to identify potential customer churn and understand customer retention patterns.
