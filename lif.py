"""
MIT License

Copyright (c) 2026 xAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import torch
import torch.nn as nn
import argparse
import logging
import matplotlib.pyplot as plt
import os

# Set up logging for production readiness
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SpikeFunction(torch.autograd.Function):
    """
    Custom autograd function for spiking with surrogate gradient.
    """
    @staticmethod
    def forward(ctx, input, threshold):
        ctx.save_for_backward(input)
        ctx.threshold = threshold
        return (input >= threshold).float()

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        threshold = ctx.threshold
        # Surrogate gradient: approximation using sigmoid derivative
        grad_input = grad_output * (1. / (1. + torch.exp(-100 * (input - threshold))))
        return grad_input, None  # None for threshold as it's not trainable

class LIFNeuron(nn.Module):
    """
    Leaky Integrate-and-Fire (LIF) Neuron Model.
    
    This class implements a basic LIF neuron using PyTorch, simulating
    spiking behavior in neuromorphic computing.
    
    Parameters:
    - tau: Time constant for membrane potential decay
    - threshold: Firing threshold
    - reset_potential: Reset potential after spike
    """
    def __init__(self, tau=0.25, threshold=1.0, reset_potential=0.0):
        super(LIFNeuron, self).__init__()
        self.tau = tau
        self.threshold = threshold
        self.reset_potential = reset_potential

    def forward(self, input_current):
        """
        Forward pass for the LIF neuron.
        
        Args:
        - input_current: Tensor of input currents (batch_size, time_steps, features)
        
        Returns:
        - spikes: Tensor of spike outputs (batch_size, time_steps, features)
        """
        batch_size, time_steps, features = input_current.shape
        mem = torch.zeros(batch_size, features, device=input_current.device)
        spikes = []

        for t in range(time_steps):
            # Membrane potential update: decay + input
            mem = mem * self.tau + input_current[:, t, :]
            
            # Check for spike with surrogate
            spike = SpikeFunction.apply(mem, self.threshold)
            spikes.append(spike)
            
            # Reset membrane if spiked
            mem = mem * (1 - spike) + self.reset_potential * spike
        
        return torch.stack(spikes, dim=1)

class SimpleSNN(nn.Module):
    """
    Simple Spiking Neural Network with one hidden layer of LIF neurons.
    
    This network simulates a basic neuromorphic chip behavior for classification or regression tasks.
    
    Parameters:
    - input_size: Number of input features
    - hidden_size: Number of hidden LIF neurons
    - output_size: Number of output neurons
    """
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleSNN, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.lif_hidden = LIFNeuron()
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.lif_output = LIFNeuron()

    def forward(self, x):
        """
        Forward pass through the SNN.
        
        Args:
        - x: Input tensor (batch_size, time_steps, input_size)
        
        Returns:
        - out: Output spikes (batch_size, time_steps, output_size)
        """
        # Assume x is already (batch, time, input); remove buggy repeat
        hidden = self.fc1(x)
        hidden_spikes = self.lif_hidden(hidden)
        
        out = self.fc2(hidden_spikes)
        out_spikes = self.lif_output(out)
        
        return out_spikes

def train(model, train_loader, optimizer, criterion, epochs=10, device='cpu'):
    """
    Training function for the SNN.
    
    Args:
    - model: SNN model
    - train_loader: DataLoader for training data
    - optimizer: Optimizer instance
    - criterion: Loss function
    - epochs: Number of training epochs
    - device: Device to train on ('cpu' or 'cuda')
    """
    model.to(device)
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            # Average spikes over time for loss calculation (batch, output)
            loss = criterion(outputs.mean(dim=1), labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        logger.info(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss / len(train_loader):.4f}")

def visualize_spikes(spikes, title='Spike Raster', save_path=None):
    """
    Visualize spike activity.
    
    Args:
    - spikes: Tensor of spikes (time_steps, neurons)
    - title: Plot title
    - save_path: Path to save the figure (optional)
    """
    plt.figure(figsize=(10, 5))
    plt.imshow(spikes.cpu().detach().numpy().T, cmap='binary', aspect='auto')
    plt.title(title)
    plt.xlabel('Time Step')
    plt.ylabel('Neuron Index')
    if save_path:
        plt.savefig(save_path)
        logger.info(f"Plot saved to {save_path}")
    plt.close()  # Close to avoid display in non-interactive env

def main():
    """
    Main function to run the SNN simulation.
    
    Parses arguments, sets up model, and runs a demo simulation.
    """
    parser = argparse.ArgumentParser(description='Production-Ready Neuromorphic Chip Simulation using PyTorch')
    parser.add_argument('--input_size', type=int, default=10, help='Input feature size')
    parser.add_argument('--hidden_size', type=int, default=20, help='Hidden layer size')
    parser.add_argument('--output_size', type=int, default=2, help='Output size')
    parser.add_argument('--time_steps', type=int, default=50, help='Simulation time steps')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for demo')
    parser.add_argument('--epochs', type=int, default=5, help='Training epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'], help='Device to run on')
    parser.add_argument('--output_dir', type=str, default='outputs', help='Directory to save outputs')
    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Demo data (random for simulation)
    inputs = torch.rand(args.batch_size, args.time_steps, args.input_size)
    labels = torch.randint(0, args.output_size, (args.batch_size,))

    # Create DataLoader (for production, replace with real dataset)
    from torch.utils.data import TensorDataset, DataLoader
    dataset = TensorDataset(inputs, labels)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    # Initialize model
    model = SimpleSNN(args.input_size, args.hidden_size, args.output_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    logger.info("Starting training...")
    train(model, loader, optimizer, criterion, args.epochs, args.device)

    # Inference example
    model.eval()
    with torch.no_grad():
        test_input = torch.rand(1, args.time_steps, args.input_size).to(args.device)
        spikes = model(test_input)
        logger.info(f"Sample output spikes shape: {spikes.shape}")

    # Visualize (save only, no show)
    visualize_spikes(spikes.squeeze(0), title='Sample Output Spikes', save_path=os.path.join(args.output_dir, 'spikes.png'))

    logger.info("Simulation complete. Outputs saved in {}".format(args.output_dir))

if __name__ == "__main__":
    main()
