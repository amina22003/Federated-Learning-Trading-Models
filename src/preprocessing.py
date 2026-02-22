import torch
import numpy as np
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "Open", "High", "Low", "Close", "Volume",
    "Returns", "MA_5", "MA_20",
    "Price_MA5_Ratio", "Price_MA20_Ratio",
    "Volatility", "Volume_Change",
    "Volume_Normalized", "Price_Range",
    "Close_Open_Ratio"
]

TARGET = "Direction"


def prepare_data(df, scaler=None, fit=False):
    """
    Prépare un DataFrame en tenseurs PyTorch.

    Args:
        df: DataFrame pandas avec les colonnes FEATURES + Direction
        scaler: StandardScaler existant (None = nouveau scaler)
        fit: True = fit le scaler sur ces données (à faire sur train uniquement)

    Returns:
        X (Tensor float32), y (Tensor long), scaler
    
    """
    df = df.copy()

    # Supprimer les lignes avec NaN sur les features ou la cible
    df = df.dropna(subset=FEATURES + [TARGET])

    X = df[FEATURES].values.astype(np.float32)
    y = df[TARGET].values

    # Convertit les labels : -1 → 0 (hausse=1, baisse/flat=0)
    y = (y > 0).astype(int)

    # Scaler
    if scaler is None:
        scaler = StandardScaler()

    if fit:
        X = scaler.fit_transform(X)
    else:
        X = scaler.transform(X)

    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)

    return X_tensor, y_tensor, scaler


def build_scalers_from_train(clients_data):
    """
    Construit un scaler par symbole à partir des données d'entraînement
    de tous les clients qui possèdent ce symbole.

    Utile pour avoir un scaler global cohérent par symbole.

    Returns:
        dict {symbol: fitted StandardScaler}
    """
    symbol_train_data = {}

    for client, symbols in clients_data.items():
        for symbol, splits in symbols.items():
            if "train" not in splits:
                continue
            df = splits["train"].dropna(subset=FEATURES)
            X = df[FEATURES].values.astype(np.float32)

            if symbol not in symbol_train_data:
                symbol_train_data[symbol] = []
            symbol_train_data[symbol].append(X)

    scalers = {}
    for symbol, arrays in symbol_train_data.items():
        combined = np.vstack(arrays)
        scaler = StandardScaler()
        scaler.fit(combined)
        scalers[symbol] = scaler

    return scalers