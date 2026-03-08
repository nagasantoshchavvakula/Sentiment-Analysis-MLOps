from src.inference import predict

def test_prediction():
    label, conf = predict("Amazing movie")
    assert label in [0,1]