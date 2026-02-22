# Federated Learning for Privacy-Preserving Collaborative Trading Models

## Overview
This project implements a Federated Learning (FL) system 
for privacy-preserving collaborative stock market prediction. 
20 decentralized clients train local models on heterogeneous 
Non-IID financial data without sharing raw information.

## Project Structure
```
FederatedTradingProject/
├── src/
│   ├── data_loader.py       # Load client datasets
│   ├── preprocessing.py     # Data preparation + scalers
│   ├── model.py             # MLP TradingModel
│   ├── federated_utils.py   # FedAvg + local training
│   └── evaluation.py        # Accuracy, F1, confusion matrix
├── notebooks/
│   ├── 01_Data_Analysis.ipynb
│   
├── requirements.txt
└── 03_federated_training.ipynb
└── README.md
```

## Installation
```bash
pip install -r requirements.txt
```

## Usage
```python
from src.data_loader import load_all_clients
from src.model import TradingModel
from src.federated_utils import train_local, federated_average

clients_data = load_all_clients("federated_data/clients")
```

## Data Preparation
Data prepared by [@kamalhamidi](https://github.com/kamalhamidi/Data-preparation-for-Federated-Learning-for-Privacy-Preserving-Collaborative-Trading-Models)
## Team
kamalhamidi
Hiba Bouhnin
Ouabdelkrim Mina

## References
- McMahan et al., FedAvg, AISTATS 2017
- Li et al., Convergence of FedAvg, ICLR 2020
