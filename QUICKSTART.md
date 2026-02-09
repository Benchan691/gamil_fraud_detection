# Quick Start Guide

## Installation

1. **Create virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

## Training a Model

1. **Prepare your dataset:**
   - Download Enron Spam dataset from Kaggle: https://www.kaggle.com/datasets/marcelwiechmann/enron-spam-data
   - Or use Sting9 dataset: https://sting9.org/dataset
   - Place CSV file in `data/raw/` directory

2. **Train the model:**
```bash
# Using Enron dataset
python training/train.py --dataset enron --dataset_path data/raw/enron_spam_data.csv

# Using custom dataset
python training/train.py --dataset custom --dataset_path path/to/your_dataset.csv

# With dataset balancing
python training/train.py --dataset enron --dataset_path data/raw/enron_spam_data.csv --balance --balance_method undersample
```

3. **Model checkpoint will be saved to:** `models/checkpoints/best_model.pt`

## Running the API

1. **Start the API server:**
```bash
python api/main.py
```

Or using uvicorn directly:
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

2. **API will be available at:**
   - Base URL: http://localhost:8000
   - API Docs: http://localhost:8000/docs
   - Health Check: http://localhost:8000/api/v1/health

## Using the API

### Python Example:
```python
import requests

response = requests.post(
    "http://localhost:8000/api/v1/detect",
    json={
        "subject": "Urgent: Verify your account",
        "body": "Click here to verify...",
        "headers": {
            "from": "noreply@suspicious-domain.com"
        }
    }
)

result = response.json()
print(f"Is Fraud: {result['is_fraud']}")
print(f"Confidence: {result['confidence']}")
```

### Using the example script:
```bash
python example_usage.py
```

### cURL Example:
```bash
curl -X POST "http://localhost:8000/api/v1/detect" \
  -H "Content-Type: application/json" \
  -d '{
    "subject": "Urgent: Verify your account",
    "body": "Click here to verify...",
    "headers": {}
  }'
```

## Dataset Format

Your CSV dataset should have the following columns (or equivalent):
- `subject`: Email subject
- `body`: Email body content
- `label`: 0 for legitimate, 1 for fraud/spam

Optional columns:
- `headers`: JSON string or dict with email headers

## Configuration

Edit `config/config.yaml` to adjust:
- Model hyperparameters
- Training settings
- API configuration
- Data paths

## Gmail Integration (Optional)

1. **Set up Gmail API credentials:**
   - Go to Google Cloud Console
   - Create a project and enable Gmail API
   - Create OAuth 2.0 credentials
   - Download credentials JSON file

2. **Use Gmail client:**
```python
from utils.gmail_client import GmailClient

client = GmailClient(credentials_path='credentials.json')
client.authenticate()
emails = client.fetch_emails(query='is:unread', max_results=10)
```

## Troubleshooting

### Model not found error:
- Make sure you've trained a model first
- Check that `models/checkpoints/best_model.pt` exists
- Verify the path in `config/config.yaml`

### Import errors:
- Make sure you're running from the project root directory
- Verify all dependencies are installed: `pip install -r requirements.txt`

### CUDA/GPU issues:
- The system will automatically use CPU if CUDA is not available
- To force CPU: Set `CUDA_VISIBLE_DEVICES=""` environment variable
