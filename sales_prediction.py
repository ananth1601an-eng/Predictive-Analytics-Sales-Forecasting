import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("data/historical_sales.csv")

# Features and Target
X = df[["Year"]]
y = df["Sales"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Existing predictions
y_pred = model.predict(X)

# Accuracy
accuracy = r2_score(y, y_pred)

print("MODEL ACCURACY")
print(f"R² Score: {accuracy:.4f}")

# Future years
future_years = pd.DataFrame({
    "Year": [2025, 2026, 2027]
})

future_predictions = model.predict(future_years)

print("\nFUTURE SALES PREDICTIONS")

for year, sales in zip(future_years["Year"], future_predictions):
    print(f"{year}: {sales:.2f}")

# Create graph
plt.figure(figsize=(8,5))

# Historical data
plt.plot(
    df["Year"],
    df["Sales"],
    marker="o",
    label="Historical Sales"
)

# Future predictions
plt.plot(
    future_years["Year"],
    future_predictions,
    marker="o",
    linestyle="--",
    label="Predicted Sales"
)

plt.title("Sales Forecast Using Linear Regression")
plt.xlabel("Year")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)

plt.savefig("outputs/sales_forecast.png")

print("\nForecast Graph Saved Successfully!")