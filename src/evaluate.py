import joblib
from src.inference import predict
from src.utils import compute_classification_metrics, save_json, print_banner


def evaluate():

    print_banner("Evaluating Model")

    test = joblib.load("data/processed/test.pkl")

    preds = []
    for text in test["review"]:
        label, _, _ = predict(text)
        preds.append(label)

    metrics = compute_classification_metrics(
        test["sentiment"],
        preds
    )

    save_json(metrics, "metrics/eval_metrics.json")

    print("Evaluation Metrics:")
    print(metrics)


if __name__ == "__main__":
    evaluate()