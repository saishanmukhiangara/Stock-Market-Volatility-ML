
import os

import numpy as np
import pandas as pd


# Load the Excel file containing the stock market data.
file_path = "data/2. Data File.xlsx"
sheets = pd.read_excel(file_path, sheet_name=None)

print("Stock Market Volatility Prediction")
print("Data Understanding and Preparation")
print("\nDataset loaded successfully!")


# Check the contents of each sheet in the Excel file.
print("\nAvailable sheets:")

for sheet_name, data in sheets.items():

    print("\nSheet:", sheet_name)
    print("Shape:", data.shape)

    # Remove extra spaces from column names.
    data.columns = [
        " ".join(str(col).split()).strip()
        for col in data.columns
    ]

    print("Columns:", data.columns.tolist())

    print("\nMissing values:")
    print(data.isnull().sum().to_string())


# Select the sheet that contains the NIFTY 50 column.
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
    print("\nCould not find a sheet containing NIFTY 50.")
    raise SystemExit


# Clean the selected dataset.
df.columns = [
    " ".join(str(col).split()).strip()
    for col in df.columns
]

# Check that the columns needed for the analysis are available.
if "Date" not in df.columns or "NIFTY 50" not in df.columns:
    raise ValueError("The selected sheet must contain Date and NIFTY 50 columns.")

# Convert dates and numerical columns to the correct data types.
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

for col in df.columns:
    if col != "Date":
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Arrange the observations by date.
df = df.sort_values("Date").reset_index(drop=True)


# Display the cleaned dataset.
print("\nCleaned dataset")
print("Dataset shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nDate range:")
print("Start:", df["Date"].min())
print("End:", df["Date"].max())

print("\nMissing values:")
print(df.isnull().sum())

print("\nFirst five observations:")
print(df.head().to_string(index=False))


# Check for duplicate records and inspect the data types.
print("\nData quality check")

print("\nDuplicate dates:", df["Date"].duplicated().sum())
print("Duplicate rows:", df.duplicated().sum())

print("\nData types:")
print(df.dtypes)

print("\nSummary statistics:")
print(df.describe().to_string())


# Calculate monthly NIFTY 50 log returns.
df["NIFTY_Return"] = (
    np.log(df["NIFTY 50"] / df["NIFTY 50"].shift(1)) * 100
)

print("\nNIFTY 50 return analysis")

print("\nFirst ten monthly returns:")
print(
    df[["Date", "NIFTY 50", "NIFTY_Return"]]
    .head(10)
    .to_string(index=False)
)

print("\nReturn statistics:")
print(df["NIFTY_Return"].describe())


# Save the processed data for the next stages of the project.
os.makedirs("results", exist_ok=True)

output_path = "results/stock_returns.csv"
df.to_csv(output_path, index=False)

print("\nProcessed data saved to:", output_path)
print("Data preparation completed successfully!")
