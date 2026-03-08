import os
import joblib
import torch
import mlflow
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)
from datasets import Dataset
from src.utils import load_config, set_seed, print_banner


# Subclass Trainer to handle labels properly
class CustomTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # Move all tensors to model device
        device = model.device
        inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}

        # Pop labels (removes it from inputs)
        labels = inputs.pop("labels", None)

        # Forward pass with labels
        outputs = model(**inputs, labels=labels) if labels is not None else model(**inputs)
        loss = outputs.loss

        return (loss, outputs) if return_outputs else loss

class SentimentModel:

    def __init__(self):

        self.config = load_config()
        set_seed(self.config["project"]["random_seed"])

        self.model_cfg = self.config["model"]
        self.train_cfg = self.config["training"]

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print_banner("Loading Tokenizer and Model")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_cfg["model_name"]
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_cfg["model_name"],
            num_labels=self.model_cfg["num_labels"]
        ).to(self.device)

    def tokenize(self, examples):
        return self.tokenizer(
            examples["review"],
            truncation=True,
            padding="max_length",
            max_length=self.model_cfg["max_length"]
        )

    def train(self):

        print_banner("Starting Model Training")

        # Load preprocessed data
        train_df = joblib.load(self.config["data"]["processed_train_path"])
        test_df = joblib.load(self.config["data"]["processed_test_path"])

        train_ds = Dataset.from_pandas(train_df)
        test_ds = Dataset.from_pandas(test_df)

        # Rename target column
        train_ds = train_ds.rename_column("sentiment", "labels")
        test_ds = test_ds.rename_column("sentiment", "labels")

        # Tokenize
        train_ds = train_ds.map(self.tokenize, batched=True)
        test_ds = test_ds.map(self.tokenize, batched=True)

        # Remove unwanted columns
        columns_to_remove = ["review"]
        if "__index_level_0__" in train_ds.column_names:
            columns_to_remove.append("__index_level_0__")
        if "token_type_ids" in train_ds.column_names:  # DistilBERT doesn't use this
            columns_to_remove.append("token_type_ids")

        train_ds = train_ds.remove_columns(columns_to_remove)
        test_ds = test_ds.remove_columns(columns_to_remove)
        
        # Ensure labels are long tensors (required by PyTorch)
        # train_ds = train_ds.cast_column("labels", torch.long)
        # test_ds = test_ds.cast_column("labels", torch.long)

        # Set torch format
        train_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
        test_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

        print("Train dataset columns:", train_ds.column_names)
        print("Test dataset columns:", test_ds.column_names)

        args = TrainingArguments(
            output_dir="models/trained/model",
            num_train_epochs=int(self.train_cfg["epochs"]),
            per_device_train_batch_size=int(self.train_cfg["batch_size"]),
            per_device_eval_batch_size=int(self.train_cfg["batch_size"]),
            learning_rate=float(self.train_cfg["learning_rate"]),
            weight_decay=float(self.train_cfg["weight_decay"]),
            eval_strategy=self.train_cfg["eval_strategy"],
            logging_steps=int(self.train_cfg["logging_steps"]),
            save_strategy="epoch",
            load_best_model_at_end=True
        )

        trainer = CustomTrainer(
            model=self.model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=test_ds
        )

        # MLflow logging
        mlflow.set_experiment(self.config["mlflow"]["experiment_name"])
        mlflow.start_run()
        mlflow.log_params(self.train_cfg)

        trainer.train()

        metrics = trainer.evaluate()
        mlflow.log_metrics(metrics)

        os.makedirs("models/trained", exist_ok=True)
        trainer.save_model("models/trained/model")

        mlflow.end_run()

        print("Model training completed!")
        print("Metrics:", metrics)


if __name__ == "__main__":
    SentimentModel().train()