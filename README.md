# Email Fraud Detection System

A deep learning-based email fraud detection system using transformer models (BERT/RoBERTa) to identify phishing emails, spam, and other fraudulent messages.

## Features

- **Transformer-based Model**: Fine-tuned BERT/RoBERTa for email fraud detection
- **Feature Fusion**: Combines transformer embeddings with engineered features (headers, URLs, sender info)
- **REST API**: FastAPI service for real-time email analysis
- **Multiple Dataset Support**: Sting9, Enron, and custom datasets
- **Gmail Integration**: Optional Gmail API helper for email fetching

## Project Structure

```
gmail_fraud_detection/
├── config/              # Configuration files
├── data/               # Data loading and preprocessing
├── models/             # Model definitions
├── training/           # Training scripts
├── api/               # REST API service
├── utils/             # Utility functions
└── notebooks/         # Jupyter notebooks
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd gmail_fraud_detection
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up environment variables (optional):
```bash
cp .env.example .env
# Edit .env with your credentials
```

## Usage

### Training the Model

1. Prepare your datasets in `data/raw/` directory or configure dataset loaders
2. Run training:
```bash
python training/train.py
```

### Running the API Service

1. Ensure you have a trained model checkpoint at `models/checkpoints/best_model.pt`
2. Start the API server:
```bash
python api/main.py
# Or using uvicorn directly:
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

3. The API will be available at `http://localhost:8000`
   - API docs: `http://localhost:8000/docs`
   - Health check: `http://localhost:8000/api/v1/health`

### Using the API

**Detect fraud in a single email:**
```bash
curl -X POST "http://localhost:8000/api/v1/detect" \
  -H "Content-Type: application/json" \
  -d '{
    "subject": "Urgent: Verify your account",
    "body": "Click here to verify your account...",
    "headers": {
      "from": "noreply@suspicious-domain.com",
      "reply-to": "different@domain.com"
    }
  }'
```

**Response:**
```json
{
  "is_fraud": true,
  "confidence": 0.94,
  "risk_score": 0.87,
  "predicted_class": "phishing",
  "explanation": "Suspicious sender domain, urgency language detected"
}
```

## Datasets

The system supports multiple datasets:

1. **Sting9 Dataset**: Comprehensive anti-phishing dataset
   - Access via API or CSV download
   - URL: https://sting9.org/dataset

2. **Enron Spam Data**: Balanced spam/legitimate emails
   - Available on Kaggle
   - URL: https://www.kaggle.com/datasets/marcelwiechmann/enron-spam-data

3. **Custom Datasets**: CSV/JSON format with required fields

## Model Architecture

- **Base Model**: Pre-trained BERT or RoBERTa
- **Input**: Email text (subject + body) tokenized
- **Features**: Transformer embeddings + engineered features
- **Output**: Binary classification (fraud/legitimate) or multi-class

## Configuration

Edit `config/config.yaml` to adjust:
- Model hyperparameters
- Training settings
- API configuration
- Data paths

## Development

### Running Tests
```bash
# Add tests as needed
pytest tests/
```

### Code Style
```bash
# Format code
black .
# Lint code
flake8 .
```

## License

[Add your license here]

## Contributing

[Add contribution guidelines]

## Acknowledgments

- Hugging Face Transformers library
- Sting9 Research Initiative for dataset
- Enron Email Dataset

python training/train.py --dataset enron --dataset_path data/raw/enron_spam_data.csv
