from flask import Flask, request, jsonify
import sys
sys.path.append("..")

from src.inference import predict

app = Flask(__name__)

@app.route("/predict", methods=["POST"])
def predict_api():

    data = request.get_json()

    if "text" not in data:
        return jsonify({"error": "text missing"}), 400

    label, conf = predict(data["text"])

    return jsonify({
        "sentiment": int(label),
        "confidence": float(conf)
    })

@app.route("/health")
def health():
    return {"status": "ok"}

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)