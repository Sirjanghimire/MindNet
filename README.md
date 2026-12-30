
# MindNet 🧠

A lightweight deep learning framework built from scratch in Python and NumPy, inspired by PyTorch.

MindNet explores the mathematics and engineering behind neural networks by implementing automatic differentiation, tensor operations, backpropagation, and optimization without relying on existing deep learning frameworks for training.

## Features

- Scalar and tensor-based automatic differentiation
- Computational graphs and backpropagation
- Neurons, layers, and multilayer perceptrons
- Activation functions and loss calculations
- Matrix multiplication and broadcasting
- SGD and Adam optimizers
- Gradient verification against PyTorch
- Optimizer and framework performance benchmarking
- FastAPI backend and interactive training dashboard

## Architecture

```text
Frontend (HTML, CSS, JavaScript)
              ↓
        FastAPI Backend
              ↓
       Neural Network (MLP)
              ↓
    Tensor Autograd Engine
              ↓
       SGD / Adam Optimizer
```

## Experimental Results

### Gradient Verification

MindNet's predictions, loss, and all 17 parameter gradients matched PyTorch within floating-point precision on the tested XOR network.

Maximum numerical difference: **2.22 × 10⁻¹⁶**

### Optimizer Comparison

| Optimizer | Learning Rate | Final Loss |
|-----------|---------------|------------|
| SGD       | 0.1           | 0.002358   |
| Adam      | 0.1           | 0.00003858 |
| Adam      | 0.5           | 0.00000144 |

### Performance Benchmark

| Framework | Training Time |
|-----------|---------------|
| MindNet   | 0.280 s       |
| PyTorch   | 1.773 s       |

MindNet was approximately **6.32× faster** in this specific small-scale CPU-based XOR benchmark. This does not imply superior performance on larger networks or GPU workloads.

## Project Structure

```text
MindNet/
├── mindnet/
│   ├── engine.py                # Scalar autograd
│   ├── tensor.py                # Tensor autograd
│   ├── nn.py                    # Scalar neural networks
│   ├── tensor_nn.py             # Vectorized neural networks
│   ├── losses.py                # Loss functions
│   ├── optim.py                 # SGD and Adam
│   ├── train.py                 # Scalar training
│   ├── train_tensor.py          # Tensor training
│   ├── test_tensor.py           # Tensor tests
│   ├── verify_gradients.py      # PyTorch verification
│   ├── benchmark.py             # Optimizer benchmark
│   ├── benchmark_frameworks.py  # Framework benchmark
│   └── api.py                   # FastAPI backend
├── frontend/
│   └── index.html               # Interactive dashboard
├── requirements.txt
└── README.md
```

## Getting Started

### Installation

```bash
git clone https://github.com/Sirjanghimire/MindNet.git
cd MindNet
pip install -r requirements.txt
```

### Launch the Dashboard

```bash
python -m uvicorn api:app --app-dir mindnet --reload
```

Open http://127.0.0.1:8000/playground/

Configure the network, select an optimizer, adjust the learning rate, and visualize training loss, accuracy, and predictions.

### Run Verification and Benchmarks

PyTorch is required only for reference verification and framework benchmarking.

```bash
pip install torch
python mindnet/verify_gradients.py
python mindnet/benchmark.py
python mindnet/benchmark_frameworks.py
```

## Tech Stack

Python · NumPy · FastAPI · HTML · CSS · JavaScript

## Limitations

MindNet is an educational CPU-based framework focused on foundational deep learning operations. It is not intended to replace production frameworks such as PyTorch.

## Developer

**Sirjan Ghimire**

Computer Engineering, Howard University

Built to understand deep learning from first principles — from derivatives to a functioning neural network framework.
