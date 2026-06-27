import matplotlib.pyplot as plt
import pandas as pd
import io
import base64


# -------------------------------
# 1) Churn Yes vs No Bar Graph
# -------------------------------
def churn_distribution_graph(df):
    counts = df["Churn"].value_counts()

    plt.figure(figsize=(6,4))
    plt.bar(counts.index, counts.values)
    plt.xlabel("Churn Category")
    plt.ylabel("Number of Customers")
    plt.title("Churn Distribution (Yes vs No)")

    # SAVE GRAPH TO MEMORY
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', dpi=100)
    buffer.seek(0)
    graph_base64 = base64.b64encode(buffer.getvalue()).decode()
    plt.close()

    return graph_base64


# ------------------------------------------------
# 2) Individual Customer Churn Probability Graph
# ------------------------------------------------
def churn_probability_graph(probabilities):
    plt.figure(figsize=(8,4))
    plt.bar(range(len(probabilities)), probabilities)
    plt.xlabel("Customer Index")
    plt.ylabel("Churn Probability (%)")
    plt.title("Churn Probability for Each Customer")

    # SAVE GRAPH TO MEMORY
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', dpi=100)
    buffer.seek(0)
    graph_base64 = base64.b64encode(buffer.getvalue()).decode()
    plt.close()

    return graph_base64
