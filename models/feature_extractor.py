"""Feature extraction from email metadata."""

from typing import Dict, Optional
import torch
import torch.nn as nn

from data.preprocessing import EmailPreprocessor, get_feature_order


class FeatureExtractor(nn.Module):
    """Neural network feature extractor for engineered features."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 128, output_dim: int = 64):
        """
        Initialize feature extractor.
        
        Args:
            input_dim: Dimension of input feature vector
            hidden_dim: Hidden layer dimension
            output_dim: Output dimension for feature embeddings
        """
        super(FeatureExtractor, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, output_dim),
            nn.ReLU()
        )
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through feature extractor.
        
        Args:
            features: Input feature tensor of shape (batch_size, input_dim)
        
        Returns:
            Feature embeddings of shape (batch_size, output_dim)
        """
        return self.network(features)


class EmailFeatureExtractor:
    """Extract features from email for inference."""
    
    def __init__(self):
        self.preprocessor = EmailPreprocessor()
        self.feature_order = get_feature_order()
    
    def extract(self, subject: str, body: str, headers: Optional[Dict] = None) -> torch.Tensor:
        """
        Extract features from email.
        
        Args:
            subject: Email subject
            body: Email body
            headers: Email headers dictionary
        
        Returns:
            Feature tensor
        """
        features = self.preprocessor.extract_features(subject, body, headers)
        feature_vector = self.preprocessor.get_feature_vector(features, self.feature_order)
        return torch.tensor(feature_vector, dtype=torch.float32)
