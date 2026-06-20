import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load Dataset
df = pd.read_csv("car data.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# -------------------------
# Feature Engineering
# -------------------------

current_year = 2025
df['Car_Age'] = current_year - df['Year']

# Drop unnecessary columns
df.drop(['Car_Name', 'Year'], axis=1, inplace=True)

# Convert categorical data
df = pd.get_dummies(
    df,
    columns=['Fuel_Type', 'Selling_type', 'Transmission'],
    drop_first=True
)

print("\nColumns After Encoding:")
print(df.columns)

# -------------------------
# Graph 1 - Price Distribution
# -------------------------

plt.figure(figsize=(8,5))
sns.histplot(df['Selling_Price'], bins=20, kde=True)

plt.title("Selling Price Distribution")
plt.savefig("graph1_price_distribution.png")
plt.show()

# -------------------------
# Graph 2 - Present Price vs Selling Price
# -------------------------

plt.figure(figsize=(8,5))
sns.scatterplot(
    x='Present_Price',
    y='Selling_Price',
    data=df
)

plt.title("Present Price vs Selling Price")
plt.savefig("graph2_present_vs_selling.png")
plt.show()

# -------------------------
# Graph 3 - Car Age vs Selling Price
# -------------------------

plt.figure(figsize=(8,5))
sns.scatterplot(
    x='Car_Age',
    y='Selling_Price',
    data=df
)

plt.title("Car Age vs Selling Price")
plt.savefig("graph3_car_age.png")
plt.show()

# -------------------------
# Graph 4 - Correlation Heatmap
# -------------------------

plt.figure(figsize=(12,8))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap='YlGnBu'
)

plt.title("Feature Correlation Heatmap")
plt.savefig("graph4_heatmap.png")
plt.show()

# -------------------------
# Model Building
# -------------------------

X = df.drop('Selling_Price', axis=1)
y = df['Selling_Price']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# -------------------------
# Evaluation
# -------------------------

print("\nModel Evaluation")

print("MAE :", mean_absolute_error(y_test, y_pred))
print("MSE :", mean_squared_error(y_test, y_pred))
print("RMSE :", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score :", r2_score(y_test, y_pred))

# -------------------------
# Graph 5 - Actual vs Predicted
# -------------------------

plt.figure(figsize=(8,5))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")

plt.title("Actual vs Predicted Car Prices")

plt.savefig("graph5_prediction.png")
plt.show()

# -------------------------
# Future Prediction
# -------------------------

sample = X.iloc[[0]]

prediction = model.predict(sample)

print("\nSample Car Predicted Price:")
print(round(prediction[0],2), "Lakhs")

# -------------------------
# Insights
# -------------------------

print("\nKEY INSIGHTS")
print("1. Present Price has strong influence on Selling Price.")
print("2. Older cars generally have lower resale value.")
print("3. Fuel Type and Transmission affect car pricing.")
print("4. Machine Learning can estimate car prices accurately.")
print("5. Car dealerships can use such models for valuation.")