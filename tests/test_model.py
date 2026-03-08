from src.model import SentimentModel

def test_model_init():
    model = SentimentModel()
    assert model is not None