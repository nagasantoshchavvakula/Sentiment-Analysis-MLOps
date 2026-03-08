import yaml
import json
import random
import numpy as np
import torch
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# --------------------------------------------------
# CONFIG LOADER
# --------------------------------------------------

def load_config(config_path="src/config.yaml"):
    with open(config_path, "r") as file:
        return yaml.safe_load(file)


# --------------------------------------------------
# SET RANDOM SEED (Reproducibility)
# --------------------------------------------------

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# TEXT CLEANING
# --------------------------------------------------

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = text.replace("\n", " ")
    return text.strip()


# --------------------------------------------------
# METRIC CALCULATOR
# --------------------------------------------------

def compute_classification_metrics(true_labels, predictions):
    return {
        "accuracy": accuracy_score(true_labels, predictions),
        "precision": precision_score(true_labels, predictions),
        "recall": recall_score(true_labels, predictions),
        "f1": f1_score(true_labels, predictions),
    }


# --------------------------------------------------
# SAVE JSON METRICS
# --------------------------------------------------

def save_json(data, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(data, f, indent=4)


# --------------------------------------------------
# LOAD MODEL SAFELY
# --------------------------------------------------

def model_exists(path):
    return os.path.exists(path)


# --------------------------------------------------
# PRETTY PRINT
# --------------------------------------------------

def print_banner(message):
    print("\n" + "=" * 60)
    print(message)
    print("=" * 60 + "\n")