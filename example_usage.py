"""Example usage of the email fraud detection system."""

import requests
import json

# API endpoint (adjust if running on different host/port)
API_BASE_URL = "http://localhost:8000"


def detect_email_fraud(subject: str, body: str, headers: dict = None):
    """
    Example: Detect fraud in an email using the API.
    
    Args:
        subject: Email subject
        body: Email body
        headers: Email headers (optional)
    """
    url = f"{API_BASE_URL}/api/v1/detect"
    
    payload = {
        "subject": subject,
        "body": body,
        "headers": headers or {}
    }
    
    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        
        result = response.json()
        print("\n" + "="*50)
        print("FRAUD DETECTION RESULT")
        print("="*50)
        print(f"Subject: {subject[:50]}...")
        print(f"Is Fraud: {result['is_fraud']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"Risk Score: {result['risk_score']:.2%}")
        print(f"Predicted Class: {result['predicted_class']}")
        print(f"Explanation: {result['explanation']}")
        print("="*50 + "\n")
        
        return result
    except requests.exceptions.RequestException as e:
        print(f"Error calling API: {e}")
        return None


def example_legitimate_email():
    """Example with a legitimate email."""
    subject = "Meeting reminder for tomorrow"
    body = "Hi, just a reminder about our meeting tomorrow at 2 PM. See you there!"
    headers = {
        "from": "colleague@company.com",
        "reply-to": "colleague@company.com"
    }
    
    print("Example 1: Legitimate Email")
    detect_email_fraud(subject, body, headers)


def example_fraud_email():
    """Example with a fraudulent email."""
    subject = "URGENT: Verify your account immediately!"
    body = """
    Dear Customer,
    
    Your account will be suspended in 24 hours if you don't verify now!
    Click here immediately: http://bit.ly/verify-now
    
    This is urgent - act now!
    """
    headers = {
        "from": "noreply@suspicious-bank.com",
        "reply-to": "different@other-domain.com"
    }
    
    print("Example 2: Fraudulent Email")
    detect_email_fraud(subject, body, headers)


if __name__ == "__main__":
    print("Email Fraud Detection API - Example Usage")
    print("Make sure the API server is running: python api/main.py")
    print("\n")
    
    # Check API health
    try:
        health_url = f"{API_BASE_URL}/api/v1/health"
        response = requests.get(health_url)
        if response.status_code == 200:
            health = response.json()
            print(f"API Status: {health['status']}")
            print(f"Model Loaded: {health['model_loaded']}")
            print("\n")
        else:
            print("Warning: API health check failed")
    except:
        print("Warning: Could not connect to API. Make sure it's running.")
        print("Start the API with: python api/main.py\n")
    
    # Run examples
    example_legitimate_email()
    example_fraud_email()
