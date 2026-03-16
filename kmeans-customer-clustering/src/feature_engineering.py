import pandas as pd

def build_customer_features(df):

    customer_features = df.groupby("CustomerID").agg({

        "Invoice": "nunique",
        "Quantity": "sum",
        "order_amount": "sum",
        "Price": "mean",
        "StockCode": "nunique"

    }).reset_index()

    customer_features.columns = [

        "CustomerID",
        "purchase_frequency",
        "total_quantity",
        "total_spent",
        "avg_price",
        "product_variety"

    ]

    return customer_features