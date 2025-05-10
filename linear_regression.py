import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Read the CSV file, skipping the first 4 rows
header_row = 3  # zero-indexed, so line 4 is index 3
df = pd.read_csv("population_data.csv", header=header_row)

# Only keep rows where Indicator Name is 'Population, total'
df = df[df['Indicator Name'] == 'Population, total']

# Convert population columns to numeric
for year in range(1960, 2024):
    df[str(year)] = pd.to_numeric(df[str(year)], errors='coerce')

# Get the most recent year's data (2023)
latest_year = '2023'
df_filtered = df.dropna(subset=[latest_year])

# Sort by population and get top 10 countries
top_10_countries = df_filtered.nlargest(10, latest_year)

# Create bar plot of top 10 countries by population
plt.figure(figsize=(12, 6))
sns.barplot(x='Country Name', y=latest_year, data=top_10_countries)
plt.xticks(rotation=45, ha='right')
plt.xlabel("Country")
plt.ylabel("Population")
plt.title("Top 10 Countries by Population (2023)")
plt.tight_layout()
plt.show()

# Create histogram of population distribution
plt.figure(figsize=(10, 5))
sns.histplot(data=df_filtered, x=latest_year, bins=30, kde=True)
plt.xlabel("Population")
plt.ylabel("Frequency")
plt.title("Distribution of Country Populations (2023)")
plt.tight_layout()
plt.show()