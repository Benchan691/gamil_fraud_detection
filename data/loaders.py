"""Dataset loaders for various email fraud datasets."""

import os
import pandas as pd
import requests
from typing import List, Dict, Optional
from pathlib import Path


class DatasetLoader:
    """Base class for dataset loaders."""
    
    def load(self, path: str) -> pd.DataFrame:
        """Load dataset from path."""
        raise NotImplementedError
    
    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess dataset."""
        raise NotImplementedError


class EnronSpamLoader(DatasetLoader):
    """Loader for Enron Spam dataset."""
    
    def load(self, path: str) -> pd.DataFrame:
        """Load Enron spam dataset from CSV."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Dataset not found at {path}")
        
        df = pd.read_csv(path)
        return df
    
    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess Enron dataset."""
        # Standardize column names
        column_mapping = {
            'Subject': 'subject',
            'Message': 'body',
            'Message Body': 'body',
            'Email': 'body',
            'Spam': 'label',
            'Label': 'label',
            'is_spam': 'label',
            'is_fraud': 'label'
        }
        
        df = df.rename(columns=column_mapping)
        
        # Ensure required columns exist
        required_cols = ['subject', 'body', 'label']
        for col in required_cols:
            if col not in df.columns:
                if col == 'subject':
                    df['subject'] = ''
                elif col == 'body':
                    # Try to find message column
                    msg_cols = [c for c in df.columns if 'message' in c.lower() or 'body' in c.lower()]
                    if msg_cols:
                        df['body'] = df[msg_cols[0]]
                    else:
                        df['body'] = ''
                elif col == 'label':
                    # Try to find label column
                    label_cols = [c for c in df.columns if 'spam' in c.lower() or 'label' in c.lower() or 'fraud' in c.lower()]
                    if label_cols:
                        df['label'] = df[label_cols[0]]
                    else:
                        raise ValueError(f"Could not find label column in dataset")
        
        # Fill NaN values
        df['subject'] = df['subject'].fillna('')
        df['body'] = df['body'].fillna('')
        
        # Normalize labels (0 = legitimate, 1 = fraud/spam)
        if df['label'].dtype == 'object':
            df['label'] = df['label'].astype(str).str.lower()
            df['label'] = df['label'].map({
                'spam': 1, 'fraud': 1, 'phishing': 1, '1': 1, 'true': 1, 'yes': 1,
                'ham': 0, 'legitimate': 0, '0': 0, 'false': 0, 'no': 0
            }).fillna(0).astype(int)
        else:
            df['label'] = df['label'].astype(int)
        
        # Add headers column if not present
        if 'headers' not in df.columns:
            df['headers'] = None
        
        return df[['subject', 'body', 'headers', 'label']]


class Sting9Loader(DatasetLoader):
    """Loader for Sting9 anti-phishing dataset."""
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key
        self.base_url = "https://api.sting9.org"
    
    def load_from_api(self, limit: int = 1000) -> pd.DataFrame:
        """Load data from Sting9 API."""
        if not self.api_key:
            raise ValueError("API key required for Sting9 API access")
        
        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json'
        }
        
        # Note: Actual API endpoint may vary - adjust based on Sting9 documentation
        response = requests.get(
            f"{self.base_url}/api/v1/phishing",
            headers=headers,
            params={'limit': limit}
        )
        
        if response.status_code != 200:
            raise Exception(f"API request failed: {response.status_code}")
        
        data = response.json()
        df = pd.DataFrame(data)
        return df
    
    def load_from_csv(self, path: str) -> pd.DataFrame:
        """Load Sting9 dataset from CSV file."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Dataset not found at {path}")
        
        df = pd.read_csv(path)
        return df
    
    def load(self, path: Optional[str] = None) -> pd.DataFrame:
        """Load Sting9 dataset from CSV or API."""
        if path:
            return self.load_from_csv(path)
        elif self.api_key:
            return self.load_from_api()
        else:
            raise ValueError("Either path or API key must be provided")
    
    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess Sting9 dataset."""
        # Standardize column names
        column_mapping = {
            'subject': 'subject',
            'body': 'body',
            'content': 'body',
            'text': 'body',
            'message': 'body',
            'is_phishing': 'label',
            'is_fraud': 'label',
            'label': 'label'
        }
        
        df = df.rename(columns={k: v for k, v in column_mapping.items() if k in df.columns})
        
        # Ensure required columns
        if 'subject' not in df.columns:
            df['subject'] = ''
        if 'body' not in df.columns:
            # Try to find content column
            content_cols = [c for c in df.columns if 'content' in c.lower() or 'text' in c.lower() or 'message' in c.lower()]
            if content_cols:
                df['body'] = df[content_cols[0]]
            else:
                df['body'] = ''
        
        if 'label' not in df.columns:
            # Try to find label column
            label_cols = [c for c in df.columns if 'phishing' in c.lower() or 'fraud' in c.lower() or 'label' in c.lower()]
            if label_cols:
                df['label'] = df[label_cols[0]]
            else:
                # Assume all are phishing if from Sting9
                df['label'] = 1
        
        # Normalize labels
        df['label'] = df['label'].astype(int)
        
        # Parse headers if available
        if 'headers' not in df.columns:
            df['headers'] = None
        
        return df[['subject', 'body', 'headers', 'label']]


class CustomCSVLoader(DatasetLoader):
    """Loader for custom CSV datasets."""
    
    def load(self, path: str) -> pd.DataFrame:
        """Load custom CSV dataset."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Dataset not found at {path}")
        
        # Try different encodings
        encodings = ['utf-8', 'latin-1', 'iso-8859-1']
        for encoding in encodings:
            try:
                df = pd.read_csv(path, encoding=encoding)
                return df
            except UnicodeDecodeError:
                continue
        
        raise ValueError(f"Could not decode file {path} with any encoding")
    
    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess custom dataset."""
        # Standardize column names (case-insensitive)
        df.columns = df.columns.str.lower()
        
        # Map common column name variations
        column_mapping = {
            'subject': 'subject',
            'body': 'body',
            'content': 'body',
            'text': 'body',
            'message': 'body',
            'email': 'body',
            'label': 'label',
            'is_spam': 'label',
            'is_fraud': 'label',
            'is_phishing': 'label',
            'spam': 'label',
            'fraud': 'label',
            'phishing': 'label'
        }
        
        for old_col, new_col in column_mapping.items():
            if old_col in df.columns and new_col not in df.columns:
                df[new_col] = df[old_col]
        
        # Ensure required columns
        if 'subject' not in df.columns:
            df['subject'] = ''
        if 'body' not in df.columns:
            raise ValueError("Dataset must contain 'body' or equivalent column")
        if 'label' not in df.columns:
            raise ValueError("Dataset must contain 'label' or equivalent column")
        
        # Fill NaN values
        df['subject'] = df['subject'].fillna('')
        df['body'] = df['body'].fillna('')
        
        # Normalize labels
        if df['label'].dtype == 'object':
            df['label'] = df['label'].astype(str).str.lower()
            df['label'] = df['label'].map({
                'spam': 1, 'fraud': 1, 'phishing': 1, '1': 1, 'true': 1, 'yes': 1,
                'ham': 0, 'legitimate': 0, '0': 0, 'false': 0, 'no': 0
            }).fillna(0).astype(int)
        else:
            df['label'] = df['label'].astype(int)
        
        # Add headers if not present
        if 'headers' not in df.columns:
            df['headers'] = None
        
        return df[['subject', 'body', 'headers', 'label']]


def load_dataset(dataset_type: str, path: Optional[str] = None, **kwargs) -> pd.DataFrame:
    """Convenience function to load datasets."""
    loaders = {
        'enron': EnronSpamLoader(),
        'sting9': Sting9Loader(api_key=kwargs.get('api_key')),
        'custom': CustomCSVLoader()
    }
    
    if dataset_type not in loaders:
        raise ValueError(f"Unknown dataset type: {dataset_type}. Choose from {list(loaders.keys())}")
    
    loader = loaders[dataset_type]
    df = loader.load(path) if path else loader.load()
    df = loader.preprocess(df)
    
    return df
