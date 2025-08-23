# Customer Churn Prediction Project

This project is an end-to-end data science application that predicts customer churn for a telecommunications company. It involves the entire machine learning workflow, from data cleaning and exploratory data analysis to model training, evaluation, and deployment as an interactive web application.

[![Streamlit App]](https://customerchurn-predict.streamlit.app/)

---
## 📋 Table of Contents
* [Overview](#-overview)
* [Project Workflow](#-project-workflow)
* [Key Insights](#-key-insights)
* [Technologies Used](#-technologies-used)
* [How to Run Locally](#-how-to-run-locally)

---
## 🎯 Overview

The goal of this project is to identify customers who are likely to churn (cancel their subscription). By predicting churn, the company can proactively offer incentives and take measures to retain valuable customers, thereby reducing revenue loss. The final output is an interactive web application where user inputs for a customer's details result in a real-time churn prediction.

---
## ⚙️ Project Workflow

The project followed a structured data science lifecycle:

1.  **Data Cleaning and Preprocessing:**
    * Loaded the Telco Customer Churn dataset.
    * Handled missing values and corrected data types.
    * Encoded categorical features using one-hot encoding.

2.  **Exploratory Data Analysis (EDA):**
    * Created visualizations to understand the relationships between different features and customer churn.
    * Identified key factors influencing churn, such as contract type, tenure, and internet service.

3.  **Model Training and Comparison:**
    * Trained and evaluated three different classification models:
        * Logistic Regression
        * Random Forest
        * XGBoost
    * Handled class imbalance in the training data using SMOTE (Synthetic Minority Over-sampling Technique).

4.  **Model Evaluation:**
    * The **Logistic Regression** model was selected as the best model for this business problem, as it had the best Recall score, meaning it was the most effective at identifying customers who would actually churn.

5.  **Deployment:**
    * The trained model and data scaler were saved as `.pkl` files.
    * An interactive web application was built using **Streamlit**.
    * The app was deployed on Streamlit Community Cloud.

---
## 💡 Key Insights

* **Contract Type is the Strongest Predictor:** Customers on a **Month-to-month contract** are significantly more likely to churn than those on one or two-year contracts.
* **Tenure Matters:** New customers with **low tenure** have a much higher churn rate.
* **Service Type:** Customers with **Fiber optic** internet service have a higher churn rate compared to those with DSL.

**Business Recommendation:** The company should focus retention efforts on new customers who are on month-to-month contracts with Fiber optic service. Proactively offering them a discount to switch to a yearly contract could be an effective strategy to reduce churn.

---
## 🛠️ Technologies Used

* **Python**: Core programming language.
* **Pandas**: For data manipulation and analysis.
* **Scikit-learn**: For machine learning model training and evaluation.
* **Matplotlib & Seaborn**: For data visualization.
* **Streamlit**: For building and deploying the interactive web app.
* **Joblib**: For saving and loading the machine learning model.

---
## 🚀 How to Run Locally

To run this project on your own machine, follow these steps:

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/chethansheelam/CUSTOMER_CHURN_APP.git]
    cd CUSTOMER_CHURN_APP
    ```

2.  **Create and activate a virtual environment:**
    ```bash
    # For Windows
    python -m venv venv
    venv\Scripts\activate

    # For Mac/Linux
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install the dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the Streamlit app:**
    ```bash
    streamlit run app.py
    ```
