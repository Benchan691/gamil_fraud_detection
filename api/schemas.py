"""Pydantic schemas for API request/response models."""

from pydantic import BaseModel, Field
from typing import Optional, Dict, List


class EmailHeaders(BaseModel):
    """Email headers model."""
    from_email: Optional[str] = Field(None, alias="from", description="Sender email address")
    from_name: Optional[str] = Field(None, description="Sender name")
    reply_to: Optional[str] = Field(None, alias="reply-to", description="Reply-to email")
    cc: Optional[str] = Field(None, description="CC recipients")
    bcc: Optional[str] = Field(None, description="BCC recipients")
    spf: Optional[str] = Field(None, description="SPF verification status")
    dkim: Optional[str] = Field(None, description="DKIM verification status")
    dmarc: Optional[str] = Field(None, description="DMARC verification status")
    
    class Config:
        populate_by_name = True
        allow_population_by_field_name = True


class EmailRequest(BaseModel):
    """Request model for single email detection."""
    subject: str = Field(..., description="Email subject")
    body: str = Field(..., description="Email body content")
    headers: Optional[Dict] = Field(None, description="Email headers")
    
    class Config:
        json_schema_extra = {
            "example": {
                "subject": "Urgent: Verify your account",
                "body": "Click here to verify your account...",
                "headers": {
                    "from": "noreply@suspicious-domain.com",
                    "reply-to": "different@domain.com"
                }
            }
        }


class BatchEmailRequest(BaseModel):
    """Request model for batch email detection."""
    emails: List[EmailRequest] = Field(..., description="List of emails to analyze")
    
    class Config:
        json_schema_extra = {
            "example": {
                "emails": [
                    {
                        "subject": "Urgent: Verify your account",
                        "body": "Click here to verify...",
                        "headers": {}
                    }
                ]
            }
        }


class DetectionResult(BaseModel):
    """Response model for email detection."""
    is_fraud: bool = Field(..., description="Whether email is detected as fraud")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    risk_score: float = Field(..., ge=0.0, le=1.0, description="Risk score")
    predicted_class: str = Field(..., description="Predicted class (fraud/legitimate)")
    probabilities: Dict[str, float] = Field(..., description="Class probabilities")
    explanation: Optional[str] = Field(None, description="Explanation of detection")
    features: Optional[Dict] = Field(None, description="Extracted features")
    
    class Config:
        json_schema_extra = {
            "example": {
                "is_fraud": True,
                "confidence": 0.94,
                "risk_score": 0.87,
                "predicted_class": "fraud",
                "probabilities": {
                    "legitimate": 0.06,
                    "fraud": 0.94
                },
                "explanation": "Suspicious sender domain, urgency language detected",
                "features": {
                    "url_count": 2,
                    "urgency_keywords": 3
                }
            }
        }


class BatchDetectionResult(BaseModel):
    """Response model for batch email detection."""
    results: List[DetectionResult] = Field(..., description="Detection results for each email")
    total_processed: int = Field(..., description="Total number of emails processed")
    fraud_count: int = Field(..., description="Number of fraud emails detected")


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    version: str = Field(..., description="API version")


class ModelInfoResponse(BaseModel):
    """Model information response."""
    model_name: str = Field(..., description="Model name")
    model_type: str = Field(..., description="Model type")
    num_labels: int = Field(..., description="Number of output labels")
    max_length: int = Field(..., description="Maximum sequence length")
    version: Optional[str] = Field(None, description="Model version")
