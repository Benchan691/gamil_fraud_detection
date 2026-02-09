"""Script to plot training history from a checkpoint."""

import torch
import argparse
import os
import sys

# Add project root to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from training.visualization import plot_training_history

def main():
    parser = argparse.ArgumentParser(description='Plot training history from a checkpoint')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint file')
    parser.add_argument('--output', type=str, default='logs/training_history.png', help='Path to save the plot')
    args = parser.parse_args()
    
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint file not found at {args.checkpoint}")
        return
    
    print(f"Loading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    
    if 'history' not in checkpoint:
        print("Error: 'history' not found in checkpoint")
        return
    
    history = checkpoint['history']
    print("Plotting training history...")
    plot_training_history(history, save_path=args.output)

if __name__ == '__main__':
    main()
