
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


# Load the processed stock market data.
df = pd.read_csv("results/stock_returns.csv")

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

os.makedirs("results", exist_ok=True)

sns.set_theme(style="whitegrid")

print("Exploratory Data Analysis")
print("Dataset shape:", df.shape)


# Calculate rolling volatility using the previous three monthly returns.
df["Historical_Volatility"] = (
    df["NIFTY_Return"].rolling(window=3).std()
)

print("\nHistorical volatility statistics:")
print(df["Historical_Volatility"].describe())


# Plot the monthly NIFTY 50 returns.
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
plt.close()


# Plot the rolling three-month volatility.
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
plt.close()


# Plot the economic and geopolitical indicators.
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

    plt.close()


# Calculate correlations between returns, volatility and indicators.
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
plt.close()


# Save the dataset with the calculated historical volatility.
df.to_csv(
    "results/stock_returns_with_volatility.csv",
    index=False
)

print("\nExploratory analysis completed successfully.")
print("All graphs and the updated dataset are saved in the results folder.")
