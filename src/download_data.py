import os
import pandas as pd
from datasets import load_dataset
from src.utils import load_config, print_banner

def download_dataset():

    config = load_config()
    raw_path = config["data"]["raw_data_path"]

    os.makedirs(os.path.dirname(raw_path), exist_ok=True)

    print_banner("Downloading IMDB Dataset")

    dataset = load_dataset("imdb")

    df = pd.concat([
        pd.DataFrame(dataset["train"]),
        pd.DataFrame(dataset["test"])
    ])

    df.rename(columns={"text": "review", "label": "sentiment"}, inplace=True)

    df.to_csv(raw_path, index=False)

    print("Dataset saved at:", raw_path)


if __name__ == "__main__":
    download_dataset()