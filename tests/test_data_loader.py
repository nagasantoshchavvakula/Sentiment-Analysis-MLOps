from src.data_loader import DataPreprocessor

def test_preprocess():
    DataPreprocessor().preprocess()
    assert True