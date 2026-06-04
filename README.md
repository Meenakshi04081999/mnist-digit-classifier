# MNIST Digit Classifier with PyTorch and FastAPI

A simple handwritten digit classifier built using PyTorch and deployed with FastAPI.

## Features

- Train a neural network on the MNIST dataset
- Save and load trained model weights
- REST API for digit prediction
- Interactive Swagger UI

## Installation

```bash
pip install -r requirements.txt
```

## Train

```bash
python train.py
```

## Run API

```bash
uvicorn app:app --reload
```

## API Docs

Open:

http://127.0.0.1:8000/docs
