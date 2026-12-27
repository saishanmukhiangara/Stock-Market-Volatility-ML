
import pandas as pd
import numpy as np
import os

# ==========================================
# 1. LOAD THE DATASET
# ==========================================

file_path = "data/2. Data File.xlsx"

sheets = pd.read_excel(file_path, sheet_name=None)

print("=" * 60)
print("STOCK MARKET VOLATILITY PROJECT")
print("DATASET ANALYSIS")
print("=" * 60)

print("\nDataset loaded successfully!")

# ==========================================
# 2. INSPECT ALL EXCEL SHEETS
# ==========================================

print("\n========== AVAILABLE SHEETS ==========")

for sheet_name, data in sheets.items():

    print("\nSheet:", sheet_name)
    print("Shape:", data.shape)

    # Clean column names
    data.columns = [
        " ".join(str(col).split()).strip()
        for col in data.columns
    ]

    print("Columns:", data.columns.tolist())

    print("\nMissing values:")
    print(data.isnull().sum().to_string())


# ==========================================
# 3. SELECT THE SHEET WITH NIFTY 50 DATA
# ==========================================

df = None

for sheet_name, data in sheets.items():

    normalized_columns = [
        str(col).strip().upper()
        for col in data.columns
    ]

    if "NIFTY 50" in normalized_columns:

        df = data.copy()

        print("\nSelected sheet:", sheet_name)
        break

if df is None:

    print("\nERROR: Could not find a sheet containing NIFTY 50.")
    print("Please check the column names printed above.")
    raise SystemExit


# ==========================================
# 4. CLEAN AND PREPARE THE DATA
# ==========================================

# Remove unnecessary spaces from column names
df.columns = [
    " ".join(str(col).split()).strip()
    for col in df.columns
]

# Convert date column
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# Convert numerical columns
for col in df.columns:

    if col != "Date":
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Sort observations chronologically
df = df.sort_values("Date").reset_index(drop=True)

print("\n========== CLEANED DATASET ==========")

print("\nDataset shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nDate range:")
print("Start:", df["Date"].min())
print("End:", df["Date"].max())

print("\nMissing values:")
print(df.isnull().sum())

print("\nFirst five observations:")
print(df.head().to_string(index=False))


# ==========================================
# 5. CHECK DATA QUALITY
# ==========================================

print("\n========== DATA QUALITY CHECK ==========")

print("\nDuplicate dates:", df["Date"].duplicated().sum())

print("\nDuplicate rows:", df.duplicated().sum())

print("\nData types:")
print(df.dtypes)

print("\nSummary statistics:")
print(df.describe().to_string())


# ==========================================
# 6. CALCULATE NIFTY 50 MONTHLY RETURNS
# ==========================================

df["NIFTY_Return"] = (
    np.log(df["NIFTY 50"] / df["NIFTY 50"].shift(1)) * 100
)

print("\n========== STOCK RETURN ANALYSIS ==========")

print("\nFirst ten monthly returns:")

print(
    df[["Date", "NIFTY 50", "NIFTY_Return"]]
    .head(10)
    .to_string(index=False)
)

print("\nReturn statistics:")
print(df["NIFTY_Return"].describe())


# ==========================================
# 7. SAVE THE PROCESSED DATA
# ==========================================

os.makedirs("results", exist_ok=True)

output_path = "results/stock_returns.csv"

df.to_csv(output_path, index=False)

print("\n========== PROJECT UPDATE ==========")

print("Processed data saved to:", output_path)

print("\nData analysis completed successfully!")
