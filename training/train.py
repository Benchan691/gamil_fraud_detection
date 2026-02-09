"""Main training script."""

import os
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import yaml
import torch
from torch.utils.data import DataLoader
import argparse

from data.loaders import load_dataset
from data.utils import split_data, balance_dataset
from data.dataset import EmailFraudDataset
from models.transformer_model import create_model
from training.trainer import Trainer
from training.evaluate import evaluate_model, print_evaluation_report


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description='Train email fraud detection model')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to config file')
    parser.add_argument('--dataset', type=str, required=True,
                       choices=['enron', 'sting9', 'custom'],
                       help='Dataset type to use')
    parser.add_argument('--dataset_path', type=str, default=None,
                       help='Path to dataset file')
    parser.add_argument('--balance', action='store_true',
                       help='Balance dataset before training')
    parser.add_argument('--balance_method', type=str, default='undersample',
                       choices=['undersample', 'oversample'],
                       help='Method for balancing dataset')
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Load model config
    model_config_path = "config/model_config.yaml"
    if os.path.exists(model_config_path):
        with open(model_config_path, 'r') as f:
            model_config = yaml.safe_load(f)
            config.update(model_config)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load dataset
    print(f"\nLoading {args.dataset} dataset...")
    dataset_kwargs = {}
    if args.dataset == 'sting9':
        # You can set STING9_API_KEY in environment or config
        api_key = os.getenv('STING9_API_KEY')
        if api_key:
            dataset_kwargs['api_key'] = api_key
    
    df = load_dataset(args.dataset, args.dataset_path, **dataset_kwargs)
    print(f"Loaded {len(df)} samples")
    print(f"Label distribution:\n{df['label'].value_counts()}")
    
    # Balance dataset if requested
    if args.balance:
        print(f"\nBalancing dataset using {args.balance_method}...")
        df = balance_dataset(df, method=args.balance_method)
        print(f"After balancing: {len(df)} samples")
        print(f"Label distribution:\n{df['label'].value_counts()}")
    
    # Split data
    data_config = config.get('data', {})
    train_df, val_df, test_df = split_data(
        df,
        train_ratio=data_config.get('train_split', 0.7),
        val_ratio=data_config.get('val_split', 0.15),
        test_ratio=data_config.get('test_split', 0.15),
        random_seed=data_config.get('random_seed', 42)
    )
    
    print(f"\nData splits:")
    print(f"Train: {len(train_df)} samples")
    print(f"Val:   {len(val_df)} samples")
    print(f"Test:  {len(test_df)} samples")
    
    # Create datasets
    model_config = config.get('model', {})
    tokenizer_name = model_config.get('name', 'bert-base-uncased')
    max_length = model_config.get('max_length', 512)
    
    train_dataset = EmailFraudDataset(train_df, tokenizer_name, max_length)
    val_dataset = EmailFraudDataset(val_df, tokenizer_name, max_length)
    test_dataset = EmailFraudDataset(test_df, tokenizer_name, max_length)
    
    # Create data loaders
    train_config = config.get('training', {})
    batch_size = train_config.get('batch_size', 16)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0  # Set to 0 for Windows compatibility
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    # Create model
    print(f"\nCreating model: {tokenizer_name}")
    model = create_model(config)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Create trainer
    checkpoint_dir = config.get('api', {}).get('model_path', 'models/checkpoints')
    checkpoint_dir = os.path.dirname(checkpoint_dir) if os.path.dirname(checkpoint_dir) else checkpoint_dir
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        config=config,
        checkpoint_dir=checkpoint_dir
    )
    
    # Train
    history = trainer.train()
    
    # Evaluate on test set
    print("\n" + "="*50)
    print("Evaluating on test set...")
    print("="*50)
    
    num_classes = model_config.get('num_labels', 2)
    test_metrics, y_true, y_pred, y_proba = evaluate_model(
        model=trainer.model,
        dataloader=test_loader,
        device=device,
        num_classes=num_classes
    )
    
    print_evaluation_report(test_metrics, y_true, y_pred)
    
    print("Training and evaluation completed!")


if __name__ == '__main__':
    main()
