import pandas as pd

def load_data(path):

    df = pd.read_excel(path)

    return df


def clean_data(df):

    df = df.dropna(subset=["CustomerID"])

    df = df[df["Quantity"] > 0]

    df = df[df["Price"] > 0]

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    df["order_amount"] = df["Quantity"] * df["Price"]

    return df