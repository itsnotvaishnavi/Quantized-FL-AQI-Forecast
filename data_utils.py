import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def load_city_data(city_name):
    filepath = f"data/{city_name}_PM25.csv"
    print(f"📂 Loading data for: {filepath}")
    df = pd.read_csv(filepath)

    # Interpolate missing PM2.5 values
    df['PM2.5'] = df['PM2.5'].interpolate().ffill().bfill()

    # Generate lag features (e.g., previous 5 hours)
    window_size = 5
    features, targets = [], []
    for i in range(len(df) - window_size):
        features.append(df['PM2.5'].iloc[i:i+window_size].values)
        targets.append(df['PM2.5'].iloc[i+window_size])
    
    X = np.array(features)
    y = np.array(targets)

    # Normalize features
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # Split into train/test
    split_index = int(0.8 * len(X_scaled))
    X_train = X_scaled[:split_index]
    y_train = y[:split_index]
    X_test = X_scaled[split_index:]
    y_test = y[split_index:]

    return X_train, y_train, X_test, y_test
