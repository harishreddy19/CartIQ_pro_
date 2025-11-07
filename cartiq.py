import pandas as pd

def load_and_process(path):
    """
    Load CSV or Excel file into a DataFrame
    """
    if path.endswith(".csv"):
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path)
    return df


def segment_customers(df):
    """
    RFM-based customer segmentation for dashboards
    """

    # Ensure InvoiceDate is datetime
    if "InvoiceDate" in df.columns:
        df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], errors='coerce')

    # Drop rows with missing Customer ID
    df = df.dropna(subset=['Customer ID'])

    # Create revenue column if Quantity and Price exist
    if "Quantity" in df.columns and "Price" in df.columns:
        df["Revenue"] = df["Quantity"] * df["Price"]
    else:
        df["Revenue"] = df.get("Price", 0)

    # Create a reference date
    reference_date = df['InvoiceDate'].max()

    # Compute RFM metrics
    rfm = df.groupby('Customer ID').agg({
        'InvoiceDate': lambda x: (reference_date - x.max()).days,  # Recency
        'Invoice': 'count',                                       # Frequency
        'Revenue': 'sum'                                          # Monetary
    }).rename(columns={
        'InvoiceDate': 'Recency',
        'Invoice': 'Frequency',
        'Revenue': 'Monetary'
    })

    # --- Segmentation Logic ---
    def assign_segment(row):
        if row['Recency'] < 30 and row['Frequency'] > 20 and row['Monetary'] > 1000:
            return 'VIP'
        elif row['Recency'] < 60 and row['Frequency'] > 10:
            return 'Loyal'
        elif row['Recency'] < 30 and row['Frequency'] <= 5:
            return 'New'
        elif row['Recency'] > 180:
            return 'Lost'
        elif row['Recency'] > 90:
            return 'At Risk'
        else:
            return 'Others'

    rfm['Segment'] = rfm.apply(assign_segment, axis=1)

    return rfm.reset_index()
