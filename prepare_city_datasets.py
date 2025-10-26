# prepare_city_datasets.py
import pandas as pd
import os

df = pd.read_csv("city_hour.csv")  # Full dataset

cities = ["Delhi", "Hyderabad", "Bengaluru"]

os.makedirs("data", exist_ok=True)

for city in cities:
    city_df = df[df["City"] == city].copy()
    if not city_df.empty:
        city_df.to_csv(f"data/{city}_PM25.csv", index=False)
        print(f"Saved: {city}_PM25.csv with {len(city_df)} rows")
    else:
        print(f"⚠️ No data found for {city}")
