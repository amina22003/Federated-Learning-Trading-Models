import copy
import torch
import torch.optim as optim


def federated_average(models):
    """
    Federated Averaging (FedAvg) — moyenne des poids de tous les modèles locaux.
    Correction : utilise torch.stack + mean() pour une agrégation correcte.
    """
    if len(models) == 0:
        raise ValueError("No local models were trained — check data loading or training loop")

    avg_model = copy.deepcopy(models[0])
    avg_state = avg_model.state_dict()

    for key in avg_state.keys():
        # Stack tous les tenseurs et faire la moyenne
        stacked = torch.stack([m.state_dict()[key].float() for m in models], dim=0)
        avg_state[key] = stacked.mean(dim=0)

    avg_model.load_state_dict(avg_state)
    return avg_model


def train_local(model, X, y, epochs=3, lr=0.001):
    """
    Entraînement local sur les données d'un client.
    Correction : utilise .clone().detach() pour éviter les UserWarnings PyTorch.
    """
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Conversion correcte : évite les warnings si X/y sont déjà des tenseurs
    if not isinstance(X, torch.Tensor):
        X = torch.tensor(X, dtype=torch.float32)
    else:
        X = X.clone().detach().float()

    if not isinstance(y, torch.Tensor):
        y = torch.tensor(y, dtype=torch.long)
    else:
        y = y.clone().detach().long()

    model.train()

    for epoch in range(epochs):
        optimizer.zero_grad()
        output = model(X)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()

    return model