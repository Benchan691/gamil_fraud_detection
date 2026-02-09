"""Email text preprocessing and feature extraction."""

import re
import html
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse
import pandas as pd
from bs4 import BeautifulSoup


class EmailPreprocessor:
    """Preprocess email text and extract features."""
    
    def __init__(self):
        # Common suspicious domains (can be expanded)
        self.suspicious_domains = [
            'bit.ly', 'tinyurl.com', 't.co', 'goo.gl', 'ow.ly',
            'short.link', 'rebrand.ly', 'cutt.ly'
        ]
        
        # Urgency keywords
        self.urgency_keywords = [
            'urgent', 'immediate', 'asap', 'expire', 'expiring',
            'verify now', 'act now', 'limited time', 'deadline'
        ]
    
    def clean_text(self, text: str) -> str:
        """Clean email text by removing HTML, normalizing whitespace."""
        if not text:
            return ""
        
        # Decode HTML entities
        text = html.unescape(text)
        
        # Remove HTML tags
        soup = BeautifulSoup(text, 'html.parser')
        text = soup.get_text(separator=' ')
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove excessive punctuation
        text = re.sub(r'[!]{2,}', '!', text)
        text = re.sub(r'[?]{2,}', '?', text)
        
        return text.strip()
    
    def extract_urls(self, text: str) -> List[str]:
        """Extract URLs from text."""
        url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        urls = re.findall(url_pattern, text)
        return urls
    
    def extract_domains(self, urls: List[str]) -> List[str]:
        """Extract domains from URLs."""
        domains = []
        for url in urls:
            try:
                parsed = urlparse(url)
                domain = parsed.netloc.lower()
                if domain:
                    domains.append(domain)
            except:
                continue
        return domains
    
    def check_suspicious_domains(self, domains: List[str]) -> bool:
        """Check if any domain is suspicious."""
        return any(domain in self.suspicious_domains for domain in domains)
    
    def extract_email_addresses(self, text: str) -> List[str]:
        """Extract email addresses from text."""
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        emails = re.findall(email_pattern, text)
        return emails
    
    def check_name_email_mismatch(self, sender_name: str, sender_email: str) -> bool:
        """Check if sender name and email domain mismatch."""
        if not sender_name or not sender_email:
            return False
        
        # Extract domain from email
        try:
            email_domain = sender_email.split('@')[1].lower()
            sender_name_lower = sender_name.lower()
            
            # Simple check: if domain name appears in sender name, likely match
            domain_parts = email_domain.split('.')
            main_domain = domain_parts[0] if domain_parts else ""
            
            return main_domain not in sender_name_lower and len(main_domain) > 3
        except:
            return False
    
    def count_urgency_keywords(self, text: str) -> int:
        """Count urgency keywords in text."""
        text_lower = text.lower()
        count = sum(1 for keyword in self.urgency_keywords if keyword in text_lower)
        return count
    
    def extract_features(
        self,
        subject: str,
        body: str,
        headers: Optional[Dict] = None
    ) -> Dict:
        """Extract engineered features from email."""
        features = {}
        
        # Combine subject and body
        full_text = f"{subject} {body}"
        cleaned_text = self.clean_text(full_text)
        
        # Text features
        features['text_length'] = len(cleaned_text)
        features['subject_length'] = len(subject) if subject else 0
        features['body_length'] = len(body) if body else 0
        features['urgency_keywords'] = self.count_urgency_keywords(full_text)
        features['exclamation_count'] = full_text.count('!')
        features['question_count'] = full_text.count('?')
        features['uppercase_ratio'] = sum(1 for c in full_text if c.isupper()) / max(len(full_text), 1)
        
        # URL features
        urls = self.extract_urls(full_text)
        features['url_count'] = len(urls)
        domains = self.extract_domains(urls)
        features['domain_count'] = len(set(domains))
        features['has_suspicious_domain'] = 1 if self.check_suspicious_domains(domains) else 0
        
        # Email address features
        emails = self.extract_email_addresses(full_text)
        features['email_count'] = len(emails)
        
        # Header features
        if headers:
            features['has_reply_to'] = 1 if headers.get('reply-to') else 0
            features['has_cc'] = 1 if headers.get('cc') else 0
            features['has_bcc'] = 1 if headers.get('bcc') else 0
            
            # SPF, DKIM, DMARC (if available)
            features['spf_pass'] = 1 if headers.get('spf') == 'pass' else 0
            features['dkim_pass'] = 1 if headers.get('dkim') == 'pass' else 0
            features['dmarc_pass'] = 1 if headers.get('dmarc') == 'pass' else 0
            
            # Sender features
            sender_email = headers.get('from', '')
            sender_name = headers.get('from_name', '')
            features['name_email_mismatch'] = 1 if self.check_name_email_mismatch(sender_name, sender_email) else 0
            
            # Extract sender domain
            if sender_email:
                try:
                    sender_domain = sender_email.split('@')[1] if '@' in sender_email else ''
                    features['sender_domain_length'] = len(sender_domain)
                except:
                    features['sender_domain_length'] = 0
        else:
            # Default values if no headers
            features['has_reply_to'] = 0
            features['has_cc'] = 0
            features['has_bcc'] = 0
            features['spf_pass'] = 0
            features['dkim_pass'] = 0
            features['dmarc_pass'] = 0
            features['name_email_mismatch'] = 0
            features['sender_domain_length'] = 0
        
        return features
    
    def get_feature_vector(self, features: Dict, feature_order: List[str]) -> List[float]:
        """Convert features dict to ordered vector."""
        return [float(features.get(key, 0.0)) for key in feature_order]


def get_feature_order() -> List[str]:
    """Get the order of features for consistent vectorization."""
    return [
        'text_length',
        'subject_length',
        'body_length',
        'urgency_keywords',
        'exclamation_count',
        'question_count',
        'uppercase_ratio',
        'url_count',
        'domain_count',
        'has_suspicious_domain',
        'email_count',
        'has_reply_to',
        'has_cc',
        'has_bcc',
        'spf_pass',
        'dkim_pass',
        'dmarc_pass',
        'name_email_mismatch',
        'sender_domain_length'
    ]
