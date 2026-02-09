"""PyTorch Dataset class for email fraud detection."""

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer
from typing import Dict, List, Optional, Tuple
import pandas as pd

from .preprocessing import EmailPreprocessor, get_feature_order


class EmailFraudDataset(Dataset):
    """PyTorch Dataset for email fraud detection."""
    
    def __init__(
        self,
        data: pd.DataFrame,
        tokenizer_name: str = "bert-base-uncased",
        max_length: int = 512,
        use_features: bool = True,
        feature_mean: Optional[np.ndarray] = None,
        feature_std: Optional[np.ndarray] = None
    ):
        """
        Initialize dataset.
        
        Args:
            data: DataFrame with columns ['subject', 'body', 'headers', 'label']
            tokenizer_name: Name of the tokenizer model
            max_length: Maximum sequence length
            use_features: Whether to include engineered features
            feature_mean: Mean of features (from train set) for standardization
            feature_std: Std of features (from train set) for standardization
        """
        self.data = data.reset_index(drop=True)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
        self.use_features = use_features
        self.preprocessor = EmailPreprocessor()
        self.feature_order = get_feature_order()
        self.feature_mean = feature_mean
        self.feature_std = feature_std
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single sample from the dataset."""
        row = self.data.iloc[idx]
        
        subject = str(row.get('subject', ''))
        body = str(row.get('body', ''))
        headers = row.get('headers', None)
        label = int(row.get('label', 0))
        
        # Combine subject and body for text input
        text = f"{subject} {body}".strip()
        
        # Tokenize text
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # Extract features
        if self.use_features:
            features = self.preprocessor.extract_features(subject, body, headers)
            feature_vector = self.preprocessor.get_feature_vector(features, self.feature_order)
            feature_vector = np.array(feature_vector, dtype=np.float64)
            if self.feature_mean is not None and self.feature_std is not None:
                feature_vector = (feature_vector - self.feature_mean) / self.feature_std
            feature_tensor = torch.tensor(feature_vector, dtype=torch.float32)
        else:
            feature_tensor = torch.tensor([], dtype=torch.float32)
        
        # Create sample dictionary
        sample = {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(label, dtype=torch.long),
        }
        
        if self.use_features:
            sample['features'] = feature_tensor
        
        return sample
    
    def get_class_weights(self) -> torch.Tensor:
        """Get class weights for imbalanced datasets."""
        labels = self.data['label'].values
        unique_labels, counts = torch.unique(torch.tensor(labels), return_counts=True)
        
        # Calculate inverse frequency weights
        total = len(labels)
        num_classes = len(unique_labels)
        weights = total / (num_classes * counts.float())
        
        # Normalize weights
        weights = weights / weights.sum() * num_classes
        
        return weights
