import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import torch

def load_city_data(city_name, csv_path='city_hour.csv', seq_len=48):
    df = pd.read_csv(csv_path)
    df = df[df['City'] == city_name].copy()
    df = df.sort_values('Datetime')
    df.drop(['City', 'Datetime'], axis=1, inplace=True)
    df = df.fillna(method='ffill').fillna(method='bfill')

    data = df.values
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i + seq_len])
        y.append(data[i + seq_len][0])  # target is first feature

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    return train_test_split(X, y, test_size=0.2, random_state=42)

def evaluate_model(model, X_test, y_test):
    model.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X_test, dtype=torch.float32)
        y_pred = model(X_tensor).squeeze().numpy()
        return r2_score(y_test, y_pred)
