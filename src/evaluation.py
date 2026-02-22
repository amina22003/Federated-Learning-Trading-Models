import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report


def evaluate(model, X, y):
    """
    Évalue le modèle global sur un jeu de données.
    Retourne l'accuracy (float).
    """
    model.eval()

    with torch.no_grad():
        outputs = model(X)
        preds = torch.argmax(outputs, dim=1)
        accuracy = (preds == y).float().mean().item()

    return accuracy


def evaluate_detailed(model, X, y, client_name="", symbol=""):
    """
    Évaluation complète : accuracy, F1-score, matrice de confusion.
    Retourne un dict avec toutes les métriques.
    """
    model.eval()

    with torch.no_grad():
        outputs = model(X)
        preds = torch.argmax(outputs, dim=1)

    y_true = y.numpy()
    y_pred = preds.numpy()

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    return {
        "client": client_name,
        "symbol": symbol,
        "accuracy": round(acc, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "n_samples": len(y_true)
    }


def evaluate_all_clients(global_model, clients_data, prepare_data_fn, scaler_per_symbol=None):
    """
    Évalue le modèle global sur tous les clients et tous les symboles (split test).
    
    Args:
        global_model: modèle PyTorch agrégé
        clients_data: dict chargé par load_all_clients()
        prepare_data_fn: fonction prepare_data de preprocessing.py
        scaler_per_symbol: dict {symbol: scaler} si disponible (sinon fit sur train)
    
    Returns:
        list of dicts avec les métriques par (client, symbol)
    """
    results = []

    for client, symbols in clients_data.items():
        for symbol, splits in symbols.items():

            if "test" not in splits:
                continue

            # Récupère le scaler si fourni, sinon fit sur train
            if scaler_per_symbol and symbol in scaler_per_symbol:
                X_test, y_test, _ = prepare_data_fn(
                    splits["test"],
                    scaler=scaler_per_symbol[symbol],
                    fit=False
                )
            elif "train" in splits:
                _, _, scaler = prepare_data_fn(splits["train"], fit=True)
                X_test, y_test, _ = prepare_data_fn(
                    splits["test"],
                    scaler=scaler,
                    fit=False
                )
            else:
                continue

            if X_test.shape[0] == 0:
                continue

            metrics = evaluate_detailed(global_model, X_test, y_test,
                                        client_name=client, symbol=symbol)
            results.append(metrics)

    return results