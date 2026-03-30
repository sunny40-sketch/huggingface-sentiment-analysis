# Sentiment Analysis — HuggingFace Fine-tuning

## Problem
Predict whether a movie review is positive or negative using HuggingFace Transformers.

## Dataset
- 2000 train samples, 500 test samples
- Source: IMDB dataset via HuggingFace datasets library

## Approach
- Model: distilbert-base-uncased-finetuned-sst-2-english
- Tokenizer: AutoTokenizer, max_length=128
- Optimizer: AdamW, lr=2e-5
- Epochs: 3

## Results
- Accuracy: 82%
- Class 0 (NEGATIVE) F1: 0.83
- Class 1 (POSITIVE) F1: 0.82

## Tech Stack
Python, PyTorch, HuggingFace Transformers, Datasets, Scikit-learn

## How to Run
pip install torch transformers datasets scikit-learn
jupyter notebook huggingface_sentiment.ipynb
