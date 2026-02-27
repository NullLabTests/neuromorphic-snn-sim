# Neuromorphic SNN Simulation

This repository contains a production-ready simulation of a Spiking Neural Network (SNN) using PyTorch, modeling neuromorphic chip behavior with Leaky Integrate-and-Fire (LIF) neurons.

## Features
- LIF Neuron implementation with surrogate gradients for backpropagation.
- Simple SNN with hidden and output layers.
- Training loop with demo random data.
- Spike visualization saved to outputs/spikes.png.

## Requirements
- Python 3.x
- PyTorch
- Matplotlib

## Usage
Run: `python lif.py --epochs 10` (adjust args as needed).

Licensed under MIT (see LICENSE).
