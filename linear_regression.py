# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt

# Step 1: Load dataset
df = pd.read_csv("train.csv")

# Step 2: Show columns (for verification)
print("Columns in dataset:\n", df.columns)

# Step 3: Select features (improved)
X = df[['GrLivArea', 'BedroomAbvGr', 'FullBath', 'GarageArea', 'YearBuilt']]
y = df['SalePrice']

# Step 4: Handle missing values
X = X.fillna(X.mean())
y = y.fillna(y.mean())

# Step 5: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Create and train model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 7: Predictions
y_pred = model.predict(X_test)

# Step 8: Evaluation
print("\nModel Performance:")
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Step 9: Feature importance (coefficients)
print("\nFeature Coefficients:")
for name, coef in zip(X.columns, model.coef_):
    print(f"{name}: {coef}")

# Step 10: Compare actual vs predicted
print("\nActual vs Predicted (first 10):")
for actual, pred in zip(y_test.values[:10], y_pred[:10]):
    print(f"Actual: {actual} | Predicted: {round(pred, 2)}")

# Step 11: Predict new house (NO WARNING FIXED)
new_house = pd.DataFrame(
    [[2000, 3, 2, 500, 2005]],
    columns=['GrLivArea', 'BedroomAbvGr', 'FullBath', 'GarageArea', 'YearBuilt']
)

predicted_price = model.predict(new_house)
print("\nPredicted price for new house:", round(predicted_price[0], 2))

# Step 12: Visualization
plt.scatter(y_test, y_pred)

# Ideal prediction line (perfect fit)
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle='--'
)

plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted Prices")
plt.show()

# Prevent auto close
input("\nPress Enter to exit...")