"""API route handlers."""

from fastapi import APIRouter, HTTPException, status
from typing import List

from .schemas import (
    EmailRequest, BatchEmailRequest, DetectionResult,
    BatchDetectionResult, HealthResponse, ModelInfoResponse
)
from .inference import get_inference_engine
import yaml
import os

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    try:
        # Check if model is loaded
        from api.inference import _inference_engine
        model_loaded = _inference_engine is not None
        
        return HealthResponse(
            status="healthy",
            model_loaded=model_loaded,
            version="1.0.0"
        )
    except Exception as e:
        return HealthResponse(
            status="unhealthy",
            model_loaded=False,
            version="1.0.0"
        )


@router.get("/model/info", response_model=ModelInfoResponse)
async def get_model_info():
    """Get model information."""
    try:
        # Load config
        config_path = "config/config.yaml"
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        model_config = config.get('model', {})
        
        return ModelInfoResponse(
            model_name=model_config.get('name', 'bert-base-uncased'),
            model_type="transformer",
            num_labels=model_config.get('num_labels', 2),
            max_length=model_config.get('max_length', 512),
            version="1.0.0"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error loading model info: {str(e)}"
        )


@router.post("/detect", response_model=DetectionResult)
async def detect_fraud(email: EmailRequest):
    """
    Detect fraud in a single email.
    
    Args:
        email: Email request with subject, body, and headers
    
    Returns:
        Detection result with fraud prediction
    """
    try:
        # Load config to get model path
        config_path = "config/config.yaml"
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        model_path = config.get('api', {}).get('model_path', 'models/checkpoints/best_model.pt')
        
        # Get inference engine
        inference_engine = get_inference_engine(model_path, config_path)
        
        # Convert headers dict if needed
        headers = email.headers if email.headers else {}
        
        # Make prediction
        result = inference_engine.predict(
            subject=email.subject,
            body=email.body,
            headers=headers
        )
        
        return DetectionResult(**result)
    
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model not found: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error during prediction: {str(e)}"
        )


@router.post("/batch", response_model=BatchDetectionResult)
async def detect_batch_fraud(batch_request: BatchEmailRequest):
    """
    Detect fraud in multiple emails.
    
    Args:
        batch_request: Batch email request
    
    Returns:
        Batch detection results
    """
    try:
        # Load config to get model path
        config_path = "config/config.yaml"
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        model_path = config.get('api', {}).get('model_path', 'models/checkpoints/best_model.pt')
        
        # Get inference engine
        inference_engine = get_inference_engine(model_path, config_path)
        
        # Process each email
        results = []
        fraud_count = 0
        
        for email in batch_request.emails:
            headers = email.headers if email.headers else {}
            result = inference_engine.predict(
                subject=email.subject,
                body=email.body,
                headers=headers
            )
            results.append(DetectionResult(**result))
            if result['is_fraud']:
                fraud_count += 1
        
        return BatchDetectionResult(
            results=results,
            total_processed=len(results),
            fraud_count=fraud_count
        )
    
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model not found: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error during batch prediction: {str(e)}"
        )
