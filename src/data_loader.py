import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from src.utils import load_config, clean_text, set_seed, print_banner


class DataPreprocessor:

    def __init__(self):
        self.config = load_config()

        self.raw_path = self.config["data"]["raw_data_path"]
        self.train_path = self.config["data"]["processed_train_path"]
        self.test_path = self.config["data"]["processed_test_path"]
        self.test_size = self.config["data"]["test_size"]

        set_seed(self.config["project"]["random_seed"])

    def preprocess(self):

        print_banner("Starting Data Preprocessing")

        df = pd.read_csv(self.raw_path)

        df["review"] = df["review"].apply(clean_text)

        train, test = train_test_split(
            df,
            test_size=self.test_size,
            stratify=df["sentiment"],
            random_state=self.config["project"]["random_seed"]
        )

        os.makedirs(os.path.dirname(self.train_path), exist_ok=True)

        joblib.dump(train, self.train_path)
        joblib.dump(test, self.test_path)

        print("Train saved at:", self.train_path)
        print("Test saved at:", self.test_path)
        print("Data preprocessing completed!")


if __name__ == "__main__":
    DataPreprocessor().preprocess()