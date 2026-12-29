
import os
from pathlib import Path

import gradio as gr
import pandas as pd
import joblib
import plotly.express as px


# -------------------------------
# 1. LOAD PROJECT FILES
# -------------------------------

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "churn_model.pkl")
features = list(joblib.load(BASE_DIR / "feature_columns.pkl"))

data = pd.read_csv(BASE_DIR / "Telco-Customer-Churn.csv")

data["TotalCharges"] = pd.to_numeric(
    data["TotalCharges"], errors="coerce"
)

data = data.dropna(subset=["TotalCharges"])

total_customers = len(data)
churned = int((data["Churn"] == "Yes").sum())
retained = int((data["Churn"] == "No").sum())

churn_rate = round(
    churned / total_customers * 100, 2
)


# -------------------------------
# 2. CREATE DASHBOARD CHARTS
# -------------------------------

fig1 = px.pie(
    names=["Retained", "Churned"],
    values=[retained, churned],
    hole=0.5,
    title="Customer Churn Distribution"
)

contract_data = pd.crosstab(
    data["Contract"],
    data["Churn"],
    normalize="index"
).mul(100).reset_index().melt(
    id_vars="Contract",
    var_name="Customer Status",
    value_name="Percentage"
)

fig2 = px.bar(
    contract_data,
    x="Contract",
    y="Percentage",
    color="Customer Status",
    barmode="group",
    title="Churn by Contract Type"
)

charge_data = data.groupby("Churn")[
    "MonthlyCharges"
].mean().reset_index()

fig3 = px.bar(
    charge_data,
    x="Churn",
    y="MonthlyCharges",
    color="Churn",
    title="Average Monthly Charges"
)


# -------------------------------
# 3. CUSTOMER PREDICTION
# -------------------------------

def predict_churn(
    gender, senior, partner, dependents, tenure,
    phone, multiple, internet, security, backup,
    protection, support, tv, movies, contract,
    paperless, payment, monthly, total_charges
):

    row = {column: 0 for column in features}

    row["SeniorCitizen"] = int(senior == "Yes")
    row["tenure"] = int(tenure)
    row["MonthlyCharges"] = float(monthly)
    row["TotalCharges"] = float(total_charges)

    row["gender_Male"] = int(gender == "Male")
    row["Partner_Yes"] = int(partner == "Yes")
    row["Dependents_Yes"] = int(dependents == "Yes")
    row["PhoneService_Yes"] = int(phone == "Yes")

    row["MultipleLines_No phone service"] = int(phone == "No")
    row["MultipleLines_Yes"] = int(
        phone == "Yes" and multiple == "Yes"
    )

    row["InternetService_Fiber optic"] = int(
        internet == "Fiber optic"
    )
    row["InternetService_No"] = int(internet == "No")

    services = {
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies
    }

    for service, value in services.items():

        row[service + "_No internet service"] = int(
            internet == "No"
        )

        row[service + "_Yes"] = int(
            internet != "No" and value == "Yes"
        )

    row["Contract_One year"] = int(contract == "One year")
    row["Contract_Two year"] = int(contract == "Two year")

    row["PaperlessBilling_Yes"] = int(paperless == "Yes")

    row["PaymentMethod_Credit card (automatic)"] = int(
        payment == "Credit card (automatic)"
    )

    row["PaymentMethod_Electronic check"] = int(
        payment == "Electronic check"
    )

    row["PaymentMethod_Mailed check"] = int(
        payment == "Mailed check"
    )

    input_data = pd.DataFrame(
        [[row[column] for column in features]],
        columns=features
    )

    prediction = model.predict(input_data)[0]

    score = model.predict_proba(input_data)[0][1] * 100

    if prediction == 1:
        result = "Customer is predicted to CHURN"
    else:
        result = "Customer is predicted to STAY"

    return result, round(float(score), 2)


# -------------------------------
# 4. WEBSITE DESIGN
# -------------------------------

custom_css = """
.gradio-container {
    background: #f5f3ff !important;
    font-family: Arial, sans-serif;
}

.gradio-container h1 {
    color: #312e81 !important;
    font-weight: 800;
}

.gradio-container button.primary {
    background: #6254e7 !important;
    color: white !important;
    border-radius: 10px !important;
}

.gradio-container .block {
    border-radius: 14px !important;
}
"""


# -------------------------------
# 5. CREATE WEBSITE
# -------------------------------

with gr.Blocks(
    title="Customer Churn Analytics Platform"
) as app:

    gr.Markdown(
        """
        # Customer Churn Analytics Platform

        ### AI-Powered Customer Retention and Prediction System
        """
    )

    # DASHBOARD TAB

    with gr.Tab("Analytics Dashboard"):

        gr.Markdown("## Customer Overview")

        with gr.Row():
            gr.Number(
                value=total_customers,
                label="Total Customers",
                interactive=False
            )

            gr.Number(
                value=churned,
                label="Churned Customers",
                interactive=False
            )

        with gr.Row():
            gr.Number(
                value=retained,
                label="Retained Customers",
                interactive=False
            )

            gr.Number(
                value=churn_rate,
                label="Churn Rate (%)",
                interactive=False
            )

        gr.Markdown("## Customer Analytics")

        with gr.Row():
            gr.Plot(value=fig1)
            gr.Plot(value=fig2)

        gr.Plot(value=fig3)

    # PREDICTION TAB

    with gr.Tab("Predict Customer Churn"):

        gr.Markdown("## Enter Customer Information")

        with gr.Row():

            with gr.Column():

                gender = gr.Dropdown(
                    ["Female", "Male"],
                    value="Female",
                    label="Gender"
                )

                senior = gr.Dropdown(
                    ["No", "Yes"],
                    value="No",
                    label="Senior Citizen"
                )

                partner = gr.Dropdown(
                    ["No", "Yes"],
                    value="No",
                    label="Partner"
                )

                dependents = gr.Dropdown(
                    ["No", "Yes"],
                    value="No",
                    label="Dependents"
                )

                tenure = gr.Slider(
                    0, 72, value=12,
                    step=1,
                    label="Tenure (Months)"
                )

                phone = gr.Dropdown(
                    ["Yes", "No"],
                    value="Yes",
                    label="Phone Service"
                )

                multiple = gr.Dropdown(
                    ["No", "Yes"],
                    value="No",
                    label="Multiple Lines"
                )

                internet = gr.Dropdown(
                    ["DSL", "Fiber optic", "No"],
                    value="DSL",
                    label="Internet Service"
                )

                security = gr.Dropdown(
                    ["No", "Yes"],
                    value="No",
                    label="Online Security"
                )

                backup = gr.Dropdown(
                    ["No", "Yes"],
                    value="No",
                    label="Online Backup"
                )

            with gr.Column():

                protection = gr.Dropdown(
                    ["No", "Yes"],
                    value="No",
                    label="Device Protection"
                )

                support = gr.Dropdown(
                    ["No", "Yes"],
                    value="No",
                    label="Tech Support"
                )

                tv = gr.Dropdown(
                    ["No", "Yes"],
                    value="No",
                    label="Streaming TV"
                )

                movies = gr.Dropdown(
                    ["No", "Yes"],
                    value="No",
                    label="Streaming Movies"
                )

                contract = gr.Dropdown(
                    ["Month-to-month", "One year", "Two year"],
                    value="Month-to-month",
                    label="Contract"
                )

                paperless = gr.Dropdown(
                    ["No", "Yes"],
                    value="Yes",
                    label="Paperless Billing"
                )

                payment = gr.Dropdown(
                    [
                        "Bank transfer (automatic)",
                        "Credit card (automatic)",
                        "Electronic check",
                        "Mailed check"
                    ],
                    value="Electronic check",
                    label="Payment Method"
                )

                monthly = gr.Number(
                    value=70,
                    label="Monthly Charges"
                )

                total_charges = gr.Number(
                    value=840,
                    label="Total Charges"
                )

        predict_button = gr.Button(
            "Predict Customer Churn",
            variant="primary"
        )

        prediction_result = gr.Textbox(
            label="Prediction Result"
        )

        churn_score = gr.Number(
            label="Churn Model Score (%)"
        )

        predict_button.click(
            fn=predict_churn,
            inputs=[
                gender, senior, partner, dependents, tenure,
                phone, multiple, internet, security, backup,
                protection, support, tv, movies, contract,
                paperless, payment, monthly, total_charges
            ],
            outputs=[
                prediction_result,
                churn_score
            ]
        )

    # ABOUT TAB

    with gr.Tab("About Project"):

        gr.Markdown(
            """
            ## About This Project

            **Project:** AI-Powered Customer Churn
            Prediction and Analytics Platform

            **Dataset:** Telco Customer Churn

            **Algorithm:** Balanced Logistic Regression

            **Technologies:**
            - Python
            - Pandas
            - Scikit-learn
            - Gradio
            - Plotly

            **Objective:**

            To predict customers who may leave a
            telecom service and understand customer
            retention patterns.
            """
        )


# -------------------------------
# 6. RENDER DEPLOYMENT SETTINGS
# -------------------------------

if __name__ == "__main__":

    app.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "10000")),
        share=False,
        theme=gr.themes.Soft(),
        css=custom_css
    )
    Overwriting /content/app.py
    from google.colab import files

files.download('/content/app.py')
