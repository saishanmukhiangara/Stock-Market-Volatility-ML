
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ==========================================
# 1. LOAD PROCESSED DATA
# ==========================================

df = pd.read_csv("results/stock_returns.csv")

df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values("Date").reset_index(drop=True)

os.makedirs("results", exist_ok=True)

sns.set_theme(style="whitegrid")

print("=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# ==========================================
# 2. CALCULATE ROLLING VOLATILITY
# ==========================================

# Standard deviation of returns over the
# previous three monthly observations

df["Historical_Volatility"] = (
    df["NIFTY_Return"].rolling(window=3).std()
)

print("\nVolatility statistics:")
print(df["Historical_Volatility"].describe())

# ==========================================
# 3. PLOT NIFTY 50 RETURNS
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(
    df["Date"],
    df["NIFTY_Return"],
    linewidth=1
)

plt.axhline(0, linestyle="--", alpha=0.6)

plt.title("Monthly NIFTY 50 Returns")
plt.xlabel("Date")
plt.ylabel("Log Return (%)")

plt.tight_layout()

plt.savefig("results/nifty_returns.png", dpi=300)

plt.show()

# ==========================================
# 4. PLOT HISTORICAL VOLATILITY
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(
    df["Date"],
    df["Historical_Volatility"],
    linewidth=2
)

plt.title("NIFTY 50 Rolling 3-Month Volatility")
plt.xlabel("Date")
plt.ylabel("Volatility (%)")

plt.tight_layout()

plt.savefig("results/nifty_volatility.png", dpi=300)

plt.show()

# ==========================================
# 5. ECONOMIC INDICATORS OVER TIME
# ==========================================

indicators = [
    "CPU Index",
    "MCCC Index",
    "GPR Index",
    "Oil Price",
    "Gold Price",
    "India VIX"
]

for col in indicators:

    plt.figure(figsize=(12, 4))

    plt.plot(df["Date"], df[col])

    plt.title(col + " Over Time")
    plt.xlabel("Date")
    plt.ylabel(col)

    plt.tight_layout()

    filename = col.lower().replace(" ", "_")

    plt.savefig(
        f"results/{filename}.png",
        dpi=300
    )

    plt.show()

# ==========================================
# 6. CORRELATION ANALYSIS
# ==========================================

analysis_columns = [
    "NIFTY_Return",
    "Historical_Volatility"
] + indicators

correlation = df[analysis_columns].corr()

plt.figure(figsize=(11, 8))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    center=0
)

plt.title("Correlation Between Stock Returns, Volatility and Economic Indicators")

plt.tight_layout()

plt.savefig("results/correlation_heatmap.png", dpi=300)

plt.show()

# ==========================================
# 7. SAVE UPDATED DATA
# ==========================================

df.to_csv(
    "results/stock_returns_with_volatility.csv",
    index=False
)

print("\n" + "=" * 60)
print("EXPLORATORY ANALYSIS COMPLETED!")
print("Graphs saved in the results folder.")
print("=" * 60)
