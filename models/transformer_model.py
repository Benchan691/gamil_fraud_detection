"""Transformer-based email fraud detection model."""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig
from typing import Optional

from .feature_extractor import FeatureExtractor
from data.preprocessing import get_feature_order


class EmailFraudDetector(nn.Module):
    """Transformer-based email fraud detection model with feature fusion."""
    
    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        num_labels: int = 2,
        max_length: int = 512,
        dropout: float = 0.3,
        feature_dim: int = 19,  # Number of engineered features
        use_features: bool = True,
        freeze_encoder: bool = False,
        freeze_layers: int = 0
    ):
        """
        Initialize the model.
        
        Args:
            model_name: Name of the pre-trained transformer model
            num_labels: Number of classification labels
            max_length: Maximum sequence length
            dropout: Dropout probability
            feature_dim: Dimension of engineered features
            use_features: Whether to use engineered features
            freeze_encoder: Whether to freeze transformer encoder
            freeze_layers: Number of bottom layers to freeze
        """
        super(EmailFraudDetector, self).__init__()
        
        self.model_name = model_name
        self.num_labels = num_labels
        self.max_length = max_length
        self.use_features = use_features
        
        # Load pre-trained transformer
        config = AutoConfig.from_pretrained(model_name)
        self.transformer = AutoModel.from_pretrained(model_name, config=config)
        transformer_dim = config.hidden_size
        
        # Freeze encoder if requested
        if freeze_encoder:
            for param in self.transformer.parameters():
                param.requires_grad = False
        elif freeze_layers > 0:
            # Freeze bottom layers
            for i in range(freeze_layers):
                for param in self.transformer.encoder.layer[i].parameters():
                    param.requires_grad = False
        
        # Feature extractor for engineered features
        if use_features:
            self.feature_extractor = FeatureExtractor(
                input_dim=feature_dim,
                hidden_dim=128,
                output_dim=64
            )
            # Combined dimension: transformer + features
            combined_dim = transformer_dim + 64
        else:
            self.feature_extractor = None
            combined_dim = transformer_dim
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(combined_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(128, num_labels)
        )
        
        # Initialize classifier weights
        self._init_classifier_weights()
    
    def _init_classifier_weights(self):
        """Initialize classifier weights."""
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0.0)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            input_ids: Token IDs of shape (batch_size, seq_length)
            attention_mask: Attention mask of shape (batch_size, seq_length)
            features: Engineered features of shape (batch_size, feature_dim)
        
        Returns:
            Logits of shape (batch_size, num_labels)
        """
        # Get transformer embeddings
        transformer_outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Use [CLS] token embedding
        cls_embedding = transformer_outputs.last_hidden_state[:, 0, :]
        
        # Process engineered features if available
        if self.use_features and features is not None and features.numel() > 0:
            feature_embeddings = self.feature_extractor(features)
            # Concatenate transformer and feature embeddings
            combined_embedding = torch.cat([cls_embedding, feature_embeddings], dim=1)
        else:
            combined_embedding = cls_embedding
        
        # Classification
        logits = self.classifier(combined_embedding)
        
        return logits
    
    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        features: Optional[torch.Tensor] = None
    ) -> tuple:
        """
        Make prediction with probabilities.
        
        Args:
            input_ids: Token IDs
            attention_mask: Attention mask
            features: Engineered features
        
        Returns:
            Tuple of (predicted_class, probabilities)
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(input_ids, attention_mask, features)
            probabilities = torch.softmax(logits, dim=-1)
            predicted_class = torch.argmax(probabilities, dim=-1)
        
        return predicted_class, probabilities


def create_model(config: dict) -> EmailFraudDetector:
    """
    Create model from configuration.
    
    Args:
        config: Configuration dictionary
    
    Returns:
        Initialized model
    """
    model_config = config.get('model', {})
    
    model = EmailFraudDetector(
        model_name=model_config.get('name', 'bert-base-uncased'),
        num_labels=model_config.get('num_labels', 2),
        max_length=model_config.get('max_length', 512),
        dropout=model_config.get('dropout', 0.3),
        feature_dim=model_config.get('feature_dim', 19),
        use_features=True,
        freeze_encoder=config.get('freeze_encoder', False),
        freeze_layers=config.get('freeze_layers', 0)
    )
    
    return model
