import torch
import pytest
from src.model import SimpleIrisNet

def test_model_structure():
    model = SimpleIrisNet()
    # Check input layer 4->16
    assert model.fc1.in_features == 4
    assert model.fc1.out_features == 16
    # Check hidden layer 16->16
    assert model.fc2.in_features == 16
    assert model.fc2.out_features == 16
    # Check output layer 16->3
    assert model.fc3.in_features == 16
    assert model.fc3.out_features == 3

def test_forward_pass():
    model = SimpleIrisNet()
    # Create dummy input: batch_size=5, features=4
    dummy_input = torch.randn(5, 4)
    output = model(dummy_input)
    
    # Check output shape: batch_size=5, classes=3
    assert output.shape == (5, 3)
