# LOAD FEDERATED CLIENT DATASET

import os
import pandas as pd


def load_all_clients(data_dir="clients"):
    """
    Charge les données de tous les clients depuis le dossier data_dir.

    Structure attendue :
        data_dir/
            client_00/
                CEMI_train.csv
                CEMI_val.csv
                CEMI_test.csv
            client_01/
                ...

    Returns:
        dict { client_name: { symbol: { split: DataFrame } } }
    """
    clients_data = {}

    for client in os.listdir(data_dir):
        client_path = os.path.join(data_dir, client)

        if not os.path.isdir(client_path):
            continue

        clients_data[client] = {}

        for file in os.listdir(client_path):
            if not file.endswith(".csv"):
                continue

            # Example: CEMI_train.csv → symbol="CEMI", split="train"
            symbol, split = file.replace(".csv", "").rsplit("_", 1)

            if symbol not in clients_data[client]:
                clients_data[client][symbol] = {}

            file_path = os.path.join(client_path, file)
            df = pd.read_csv(file_path)

            clients_data[client][symbol][split] = df

    return clients_data


def inspect_structure(clients_data):
    """
    Affiche la structure complète des données chargées.
    """
    for client, symbols in clients_data.items():
        print("CLIENT:", client)

        for symbol, splits in symbols.items():
            print("  SYMBOL:", symbol)
            print("   available:", list(splits.keys()))

            for split_name, df in splits.items():
                print(f"     {split_name}: {df.shape}")