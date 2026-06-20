import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("Unemployment_Rate_upto_11_2020.csv")

# Remove Extra Spaces
df.columns = df.columns.str.strip()

# Rename Columns
df.rename(columns={
    'Region':'State',
    'Region.1':'Region',
    'Estimated Unemployment Rate (%)':'Unemployment_Rate',
    'Estimated Employed':'Employed',
    'Estimated Labour Participation Rate (%)':'Labour_Participation_Rate'
}, inplace=True)

# Convert Date
df['Date'] = pd.to_datetime(df['Date'])

print("Dataset Shape:", df.shape)
print(df.head())

# ----------------------
# Graph 1
# ----------------------
plt.figure(figsize=(12,6))
top_states = df.groupby('State')['Unemployment_Rate'].mean().sort_values(ascending=False).head(10)

sns.barplot(
    x=top_states.values,
    y=top_states.index
)

plt.title("Top 10 States with Highest Unemployment")
plt.xlabel("Unemployment Rate (%)")
plt.savefig("graph1_top_states.png")
plt.show()

# ----------------------
# Graph 2
# ----------------------
monthly = df.groupby('Date')['Unemployment_Rate'].mean()

plt.figure(figsize=(12,6))
plt.plot(monthly.index, monthly.values, marker='o')

plt.title("Monthly Unemployment Trend")
plt.xlabel("Date")
plt.ylabel("Rate (%)")
plt.grid()

plt.savefig("graph2_trend.png")
plt.show()

# ----------------------
# Graph 3
# ----------------------
plt.figure(figsize=(10,6))

region_avg = df.groupby('Region')['Unemployment_Rate'].mean()

sns.barplot(
    x=region_avg.index,
    y=region_avg.values
)

plt.xticks(rotation=45)
plt.title("Region Wise Unemployment")

plt.savefig("graph3_region.png")
plt.show()

# ----------------------
# Graph 4
# ----------------------
covid = df[df['Date'] >= '2020-03-01']

plt.figure(figsize=(12,6))

sns.lineplot(
    data=covid,
    x='Date',
    y='Unemployment_Rate'
)

plt.title("Covid-19 Impact on Unemployment")

plt.savefig("graph4_covid.png")
plt.show()

# ----------------------
# Graph 5
# ----------------------
plt.figure(figsize=(10,6))

sns.scatterplot(
    data=df,
    x='Labour_Participation_Rate',
    y='Unemployment_Rate'
)

plt.title("Labour Participation vs Unemployment")

plt.savefig("graph5_scatter.png")
plt.show()

# ----------------------
# Insights
# ----------------------
before = df[df['Date'] < '2020-03-01']['Unemployment_Rate'].mean()
during = df[df['Date'] >= '2020-03-01']['Unemployment_Rate'].mean()

print("\nAverage Before Covid:", round(before,2))
print("Average During Covid:", round(during,2))

print("\nProject Completed Successfully")