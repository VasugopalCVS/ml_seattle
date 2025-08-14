import json
import pickle
import logging
from typing import Dict, List, Optional, Any
from pathlib import Path

import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.neighbors import KNeighborsRegressor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Sound Realty Housing Price Prediction API",
    description="ML API for predicting house prices in the Seattle area",
    version="1.0.0"
)

# Global variables for model and features
model: Optional[Pipeline] = None
model_features: List[str] = []
demographics_data: Optional[pd.DataFrame] = None

# Pydantic models for request/response
class HouseFeatures(BaseModel):
    bedrooms: int = Field(..., ge=0, le=20, description="Number of bedrooms")
    bathrooms: float = Field(..., ge=0, le=10, description="Number of bathrooms")
    sqft_living: int = Field(..., ge=100, le=10000, description="Square footage of living space")
    sqft_lot: int = Field(..., ge=100, le=1000000, description="Square footage of lot")
    floors: float = Field(..., ge=0.5, le=5, description="Number of floors")
    sqft_above: int = Field(..., ge=0, le=10000, description="Square footage above ground")
    sqft_basement: int = Field(..., ge=0, le=10000, description="Square footage of basement")
    zipcode: str = Field(..., min_length=5, max_length=5, description="ZIP code")

class PredictionResponse(BaseModel):
    prediction: float = Field(..., description="Predicted house price in USD")
    confidence: Optional[float] = Field(None, description="Prediction confidence score")
    model_version: str = Field(..., description="Version of the model used")
    features_used: List[str] = Field(..., description="Features used for prediction")
    
    class Config:
        protected_namespaces = ()

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    features_count: int
    
    class Config:
        protected_namespaces = ()

def load_model():
    """Load the trained model and features."""
    global model, model_features, demographics_data
    
    try:
        model_path = Path("model/model.pkl")
        features_path = Path("model/model_features.json")
        demographics_path = Path("data/zipcode_demographics.csv")
        
        if not model_path.exists():
            raise FileNotFoundError("Model file not found")
        if not features_path.exists():
            raise FileNotFoundError("Features file not found")
        if not demographics_path.exists():
            raise FileNotFoundError("Demographics file not found")
        
        # Load model
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        # Load features
        with open(features_path, 'r') as f:
            model_features = json.load(f)
        
        # Load demographics data
        demographics_data = pd.read_csv(demographics_path, dtype={'zipcode': str})
        
        logger.info(f"Model loaded successfully with {len(model_features)} features")
        return True
        
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        return False

def get_demographics_for_zipcode(zipcode: str) -> Dict[str, float]:
    """Get demographics data for a given zipcode."""
    if demographics_data is None:
        return {}
    
    zipcode_data = demographics_data[demographics_data['zipcode'] == zipcode]
    if zipcode_data.empty:
        # Return default values if zipcode not found
        return {col: 0.0 for col in demographics_data.columns if col != 'zipcode'}
    
    return zipcode_data.iloc[0].to_dict()

def prepare_features(house_data: HouseFeatures) -> pd.DataFrame:
    """Prepare features for prediction by adding demographics data."""
    # Convert house data to dict
    house_dict = house_data.dict()
    zipcode = house_dict.pop('zipcode')
    
    # Get demographics for the zipcode
    demographics = get_demographics_for_zipcode(zipcode)
    
    # Combine house features with demographics
    all_features = {**house_dict, **demographics}
    
    # Create DataFrame with only the features the model expects
    feature_df = pd.DataFrame([all_features])
    
    # Ensure all required features are present
    for feature in model_features:
        if feature not in feature_df.columns:
            feature_df[feature] = 0.0
    
    # Select only the features the model expects in the correct order
    feature_df = feature_df[model_features]
    
    return feature_df

# Load model at module level
load_model()

@app.on_event("startup")
async def startup_event():
    """Startup event."""
    logger.info("API started successfully")

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint."""
    return {"message": "Sound Realty Housing Price Prediction API", "version": "1.0.0"}

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if model is not None else "unhealthy",
        model_loaded=model is not None,
        model_version="1.0.0",
        features_count=len(model_features) if model_features else 0
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict_price(house_data: HouseFeatures):
    """Predict house price based on input features."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Prepare features
        features_df = prepare_features(house_data)
        
        # Make prediction
        prediction = model.predict(features_df)[0]
        
        # Calculate confidence (distance to nearest neighbors)
        if hasattr(model, 'named_steps') and 'kneighborsregressor' in model.named_steps:
            knn = model.named_steps['kneighborsregressor']
            distances, _ = knn.kneighbors(features_df)
            confidence = 1.0 / (1.0 + np.mean(distances))  # Simple confidence metric
        else:
            confidence = None
        
        return PredictionResponse(
            prediction=float(prediction),
            confidence=float(confidence) if confidence is not None else None,
            model_version="1.0.0",
            features_used=model_features
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/simple", response_model=PredictionResponse)
async def predict_price_simple(house_data: HouseFeatures):
    """Predict house price using only basic house features (bonus endpoint)."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Use only the basic house features (first 7 features from model_features)
        basic_features = model_features[:7]  # bedrooms, bathrooms, sqft_living, sqft_lot, floors, sqft_above, sqft_basement
        
        # Create DataFrame with only basic features
        house_dict = house_data.dict()
        zipcode = house_dict.pop('zipcode')
        
        # Get demographics for the zipcode
        demographics = get_demographics_for_zipcode(zipcode)
        
        # Combine house features with demographics
        all_features = {**house_dict, **demographics}
        
        # Create DataFrame with only the basic features the model expects
        feature_df = pd.DataFrame([all_features])
        
        # Ensure all required features are present
        for feature in model_features:
            if feature not in feature_df.columns:
                feature_df[feature] = 0.0
        
        # Select only the features the model expects in the correct order
        feature_df = feature_df[model_features]
        
        # Make prediction
        prediction = model.predict(feature_df)[0]
        
        return PredictionResponse(
            prediction=float(prediction),
            confidence=None,
            model_version="1.0.0",
            features_used=basic_features
        )
        
    except Exception as e:
        logger.error(f"Simple prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.get("/model/info")
async def get_model_info():
    """Get information about the loaded model."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "model_type": str(type(model)),
        "features_count": len(model_features),
        "features": model_features,
        "model_version": "1.0.0"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8080) 