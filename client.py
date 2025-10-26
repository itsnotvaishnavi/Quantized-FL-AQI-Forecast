import flwr as fl
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
from model.pt_model import FastTransformer
from sklearn.preprocessing import MinMaxScaler
import sys

CITY = sys.argv[1]
print(f"🌆 Starting client for city: {CITY}")

def load_data(city):
    df = pd.read_csv("data/city_hour.csv")
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df[df["City"] == city]
    df = df[["Datetime", "PM2.5"]].dropna()
    df["PM2.5"] = df["PM2.5"].astype(float)

    scaler = MinMaxScaler()
    df["PM2.5"] = scaler.fit_transform(df[["PM2.5"]])

    X, y = [], []
    seq_len = 48  # Increased from 5 to 48
    for i in range(len(df) - seq_len):
        X.append(df["PM2.5"].iloc[i:i+seq_len].values)
        y.append(df["PM2.5"].iloc[i+seq_len])

    X = np.array(X).reshape(-1, seq_len, 1)
    y = np.array(y).reshape(-1, 1)

    split = int(len(X) * 0.8)
    return (
        torch.tensor(X[:split], dtype=torch.float32),
        torch.tensor(X[split:], dtype=torch.float32),
        torch.tensor(y[:split], dtype=torch.float32),
        torch.tensor(y[split:], dtype=torch.float32),
    )

class FLClient(fl.client.NumPyClient):
    def __init__(self, model, X_train, X_test, y_train, y_test):
        self.model = model
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test

    def get_parameters(self, config=None):
        return [val.cpu().numpy() for val in self.model.state_dict().values()]

    def set_parameters(self, parameters):
        state_dict = self.model.state_dict()
        for k, v in zip(state_dict.keys(), parameters):
            state_dict[k] = torch.tensor(v)
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        print(f"📊 Input to model during fit: {self.X_train.shape}")
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()

        batch_size = 64
        num_batches = int(np.ceil(len(self.X_train) / batch_size))
        epochs = 5  # ← Multi-epoch training added

        for epoch in range(epochs):
            total_loss = 0.0
            for i in range(num_batches):
                start = i * batch_size
                end = min(start + batch_size, len(self.X_train))
                xb = self.X_train[start:end]
                yb = self.y_train[start:end]

                optimizer.zero_grad()
                pred = self.model(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / num_batches
            print(f"✅ Epoch {epoch+1} | Avg training loss: {avg_loss:.4f}")

        return self.get_parameters(), len(self.X_train), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        print(f"📊 Input to model during evaluate: {self.X_test.shape}")
        self.model.eval()
        preds = []

        with torch.no_grad():
            for i in range(len(self.X_test)):
                xb = self.X_test[i].unsqueeze(0)
                pred = self.model(xb)
                preds.append(pred.item())

        y_pred = np.array(preds)
        y_true = self.y_test.cpu().numpy().flatten()

        loss = np.mean((y_pred - y_true) ** 2)
        r2 = r2_score(y_true, y_pred)
        print(f"📉 Evaluation Loss: {loss:.4f}, 📈 R²: {r2:.4f}")
        return float(loss), len(self.X_test), {"r2": float(r2)}

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_data(CITY)
    model = FastTransformer(input_dim=1)
    client = FLClient(model, X_train, X_test, y_train, y_test)
    fl.client.start_client(server_address="localhost:8080", client=client.to_client())
