import sqlite3
import pandas as pd

base = r"data\Procument Invoice Fraud Dataset v1"

# 1. Load the 4 relational Parquet tables
invoices = pd.read_parquet(f"{base}\\invoices.parquet")
features = pd.read_parquet(f"{base}\\behavioural_features.parquet")
labels = pd.read_parquet(f"{base}\\labels.parquet")
suppliers = pd.read_parquet(f"{base}\\suppliers.parquet")

# 2. Merge invoice-level tables on invoice_id
df = invoices.merge(features, on="invoice_id", how="inner")
df = df.merge(labels[["invoice_id", "is_fraud"]], on="invoice_id", how="inner")

# 3. Merge supplier profile features on supplier_id
df = df.merge(suppliers, on="supplier_id", how="left")

# 4. Rename target to match our pipeline & drop IDs/dates/image paths
df = df.rename(columns={"is_fraud": "is_overcharge"})
drop_cols = ["invoice_id", "supplier_id", "department_id", "invoice_date", "image_path"]
df_clean = df.drop(columns=drop_cols, errors="ignore")

# 5. Save the 300,000-row merged dataset into SQLite
conn = sqlite3.connect("data/expenses.db")
df_clean.to_sql("bills", conn, if_exists="replace", index=False)
conn.close()

print(f"Saved {len(df_clean)} rows and {len(df_clean.columns)} columns into data/expenses.db!")
print("Features:", [c for c in df_clean.columns if c != "is_overcharge"])
print("\nTarget distribution:\n", df_clean["is_overcharge"].value_counts(normalize=True))
