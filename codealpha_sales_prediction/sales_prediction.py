import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load Dataset
df = pd.read_csv("Advertising.csv")

# Remove Index Column
df.drop(columns=['Unnamed: 0'], inplace=True)

print("Dataset Shape:", df.shape)
print(df.head())

print("\nMissing Values")
print(df.isnull().sum())

# -------------------------
# Graph 1 : TV vs Sales
# -------------------------

plt.figure(figsize=(8,5))
sns.scatterplot(data=df, x='TV', y='Sales')

plt.title("TV Advertising vs Sales")
plt.savefig("graph1_tv_sales.png")
plt.show()

# -------------------------
# Graph 2 : Radio vs Sales
# -------------------------

plt.figure(figsize=(8,5))
sns.scatterplot(data=df, x='Radio', y='Sales')

plt.title("Radio Advertising vs Sales")
plt.savefig("graph2_radio_sales.png")
plt.show()

# -------------------------
# Graph 3 : Newspaper vs Sales
# -------------------------

plt.figure(figsize=(8,5))
sns.scatterplot(data=df, x='Newspaper', y='Sales')

plt.title("Newspaper Advertising vs Sales")
plt.savefig("graph3_newspaper_sales.png")
plt.show()

# -------------------------
# Graph 4 : Correlation Heatmap
# -------------------------

plt.figure(figsize=(8,6))
sns.heatmap(
    df.corr(),
    annot=True,
    cmap="YlGnBu"
)

plt.title("Correlation Heatmap")
plt.savefig("graph4_heatmap.png")
plt.show()

# -------------------------
# Model Building
# -------------------------

X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# -------------------------
# Model Evaluation
# -------------------------

print("\nModel Evaluation")

print("MAE :", mean_absolute_error(y_test, y_pred))
print("MSE :", mean_squared_error(y_test, y_pred))
print("R2 Score :", r2_score(y_test, y_pred))

# -------------------------
# Graph 5 : Actual vs Predicted
# -------------------------

plt.figure(figsize=(8,5))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")

plt.title("Actual vs Predicted Sales")

plt.savefig("graph5_prediction.png")
plt.show()

# -------------------------
# Future Prediction
# -------------------------

future_sales = model.predict([[250,40,30]])

print("\nFuture Prediction")
print("TV = 250")
print("Radio = 40")
print("Newspaper = 30")

print("Predicted Sales =", round(future_sales[0],2))

# -------------------------
# Insights
# -------------------------

print("\nKEY INSIGHTS")
print("1. TV advertising has the highest impact on sales.")
print("2. Radio advertising positively affects sales.")
print("3. Newspaper advertising has comparatively lower influence.")
print("4. Linear Regression predicts sales with high accuracy.")
print("5. Increasing ad budget can improve sales performance.")