# app.py
import os
import io
import base64
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from flask import Flask, render_template, request

app = Flask(__name__)

# Base paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")


# ------------------------------------------------
# LOAD MODEL
# ------------------------------------------------
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    raise FileNotFoundError("best_model.pkl not found. Run churn_train.py first.")


# ------------------------------------------------
# LOAD ANALYTICS FROM ORIGINAL DATA
# ------------------------------------------------
if os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH)

    churn_counts = df["Churn"].value_counts()
    churn_yes = int(churn_counts.get("Yes", 0))
    churn_no = int(churn_counts.get("No", 0))
    total_customers = churn_yes + churn_no
    churn_rate = round((churn_yes / total_customers) * 100, 2) if total_customers > 0 else 0.0
else:
    churn_yes = churn_no = total_customers = 0
    churn_rate = 0.0


# ------------------------------------------------
# GRAPH FUNCTION 1: CHURN YES VS NO
# ------------------------------------------------
def generate_churn_distribution(df):
    counts = df["Churn"].value_counts()

    plt.figure(figsize=(6, 4))
    plt.bar(counts.index, counts.values, color="#4DA8FF")
    plt.xlabel("Churn Category")
    plt.ylabel("Number of Customers")
    plt.title("Churn Distribution (Yes vs No)")
    plt.tight_layout()

    buffer = io.BytesIO()
    plt.savefig(buffer, format="png")
    buffer.seek(0)
    encoded = base64.b64encode(buffer.getvalue()).decode()
    plt.close()
    return encoded


# ------------------------------------------------
# GRAPH FUNCTION 2: PROBABILITY PER CUSTOMER
# ------------------------------------------------
def generate_probability_graph(prob_list):
    plt.figure(figsize=(8, 4))
    plt.bar(range(len(prob_list)), prob_list, color="#4DA8FF")
    plt.xlabel("Customer Index")
    plt.ylabel("Churn Probability (%)")
    plt.title("Churn Probability for Each Customer")
    plt.tight_layout()

    buffer = io.BytesIO()
    plt.savefig(buffer, format="png")
    buffer.seek(0)
    encoded = base64.b64encode(buffer.getvalue()).decode()
    plt.close()
    return encoded


# ------------------------------------------------
# HOME ROUTE (single + bulk)
# ------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def index():

    prediction_text = None
    probability = None
    risk_level = None

    bulk_summary = None
    bulk_error = None

    if request.method == "POST":
        form_type = request.form.get("form_type", "single")

        # -----------------------------------
        # SINGLE CUSTOMER PREDICTION
        # -----------------------------------
        if form_type == "single":
            try:
                form = request.form

                input_dict = {
                    "gender": form.get("gender"),
                    "SeniorCitizen": int(form.get("SeniorCitizen")),
                    "Partner": form.get("Partner"),
                    "Dependents": form.get("Dependents"),
                    "tenure": float(form.get("tenure")),
                    "PhoneService": form.get("PhoneService"),
                    "MultipleLines": form.get("MultipleLines"),
                    "InternetService": form.get("InternetService"),
                    "OnlineSecurity": form.get("OnlineSecurity"),
                    "OnlineBackup": form.get("OnlineBackup"),
                    "DeviceProtection": form.get("DeviceProtection"),
                    "TechSupport": form.get("TechSupport"),
                    "StreamingTV": form.get("StreamingTV"),
                    "StreamingMovies": form.get("StreamingMovies"),
                    "Contract": form.get("Contract"),
                    "PaperlessBilling": form.get("PaperlessBilling"),
                    "PaymentMethod": form.get("PaymentMethod"),
                    "MonthlyCharges": float(form.get("MonthlyCharges")),
                    "TotalCharges": float(form.get("TotalCharges")),
                }

                input_df = pd.DataFrame([input_dict])
                proba = model.predict_proba(input_df)[0][1]
                pred = model.predict(input_df)[0]

                probability = round(float(proba) * 100, 2)

                if pred == 1:
                    prediction_text = "High churn risk: Customer is likely to CHURN."
                    risk_level = "high"
                else:
                    prediction_text = "Low churn risk: Customer is likely to STAY."
                    risk_level = "low"

            except Exception as e:
                prediction_text = f"Error: {e}"
                risk_level = "error"

        # -----------------------------------
        # BULK CSV UPLOAD
        # -----------------------------------
        elif form_type == "bulk":
            file = request.files.get("customer_file")

            if not file or file.filename == "":
                bulk_error = "Please upload a valid CSV file."
            else:
                try:
                    df_input = pd.read_csv(file)

                    if "Churn" in df_input.columns:
                        df_features = df_input.drop(columns=["Churn"])
                    else:
                        df_features = df_input

                    # Clean spaces in numeric columns
                    for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
                        if col in df_features.columns:
                            df_features[col] = df_features[col].replace(" ", None)
                            df_features[col] = pd.to_numeric(df_features[col], errors="coerce").fillna(0)

                    proba = model.predict_proba(df_features)[:, 1] * 100
                    preds = model.predict(df_features)

                    df_result = df_features.copy()
                    df_result["churn_probability"] = proba
                    df_result["prediction"] = preds

                    total_rows = len(df_result)
                    high = int((df_result["prediction"] == 1).sum())
                    low = int((df_result["prediction"] == 0).sum())

                    bulk_summary = {
                        "total": total_rows,
                        "high_risk": high,
                        "low_risk": low,
                    }

                except Exception as e:
                    bulk_error = f"Error: {e}"

    return render_template(
        "index.html",
        churn_rate=churn_rate,
        total_customers=total_customers,
        churn_yes=churn_yes,
        churn_no=churn_no,
        prediction_text=prediction_text,
        probability=probability,
        risk_level=risk_level,
        bulk_summary=bulk_summary,
        bulk_error=bulk_error,
    )


# ------------------------------------------------
# ANALYTICS PAGE (graphs)
# ------------------------------------------------
@app.route("/analytics")
def analytics():

    df = pd.read_csv(DATA_PATH)

    # CLEAN NUMERIC COLUMNS (Fix for ValueError: ' ')
    for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
        if col in df.columns:
            df[col] = df[col].replace(" ", None)
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Graph 1: Churn Yes vs No
    graph1 = generate_churn_distribution(df)

    # Graph 2: Churn probability bar graph
    df_features = df.drop(columns=["Churn"])
    probabilities = model.predict_proba(df_features)[:, 1] * 100
    graph2 = generate_probability_graph(probabilities)

    return render_template("analytics.html", graph1=graph1, graph2=graph2)


# ------------------------------------------------
# RUN APP
# ------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
