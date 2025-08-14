#!/usr/bin/env python3
"""
Test script for the Sound Realty Housing Price Prediction API.
This script demonstrates the API functionality using examples from future_unseen_examples.csv.
"""

import json
import requests
import pandas as pd
import time
from typing import Dict, Any

# API configuration
BASE_URL = "http://127.0.0.1:8080"
API_ENDPOINTS = {
    "health": f"{BASE_URL}/health",
    "predict": f"{BASE_URL}/predict",
    "predict_simple": f"{BASE_URL}/predict/simple",
    "model_info": f"{BASE_URL}/model/info"
}

def test_health_check():
    """Test the health check endpoint."""
    print("Testing health check...")
    try:
        response = requests.get(API_ENDPOINTS["health"])
        response.raise_for_status()
        health_data = response.json()
        print(f"Health check passed: {health_data}")
        return health_data["model_loaded"]
    except requests.exceptions.RequestException as e:
        print(f"Health check failed: {e}")
        return False

def test_model_info():
    """Test the model info endpoint."""
    print("\nTesting model info...")
    try:
        response = requests.get(API_ENDPOINTS["model_info"])
        response.raise_for_status()
        model_info = response.json()
        print(f"Model info: {model_info}")
        return True
    except requests.exceptions.RequestException as e:
        print(f"Model info failed: {e}")
        return False

def load_test_data():
    """Load test data from future_unseen_examples.csv."""
    try:
        df = pd.read_csv("data/future_unseen_examples.csv")
        print(f"Loaded {len(df)} test examples")
        return df
    except FileNotFoundError:
        print("Test data file not found")
        return None

def prepare_house_data(row: pd.Series) -> Dict[str, Any]:
    """Prepare house data for API request."""
    return {
        "bedrooms": int(row["bedrooms"]),
        "bathrooms": float(row["bathrooms"]),
        "sqft_living": int(row["sqft_living"]),
        "sqft_lot": int(row["sqft_lot"]),
        "floors": float(row["floors"]),
        "sqft_above": int(row["sqft_above"]),
        "sqft_basement": int(row["sqft_basement"]),
        "zipcode": str(int(row["zipcode"]))  # Convert to int first to handle float zipcodes
    }

def test_prediction_endpoint(endpoint: str, house_data: Dict[str, Any], test_name: str):
    """Test a prediction endpoint."""
    print(f"\nTesting {test_name}...")
    try:
        response = requests.post(API_ENDPOINTS[endpoint], json=house_data)
        response.raise_for_status()
        prediction = response.json()
        print(f"{test_name} successful:")
        print(f"   Predicted price: ${prediction['prediction']:,.2f}")
        if prediction.get('confidence'):
            print(f"   Confidence: {prediction['confidence']:.3f}")
        print(f"   Features used: {len(prediction['features_used'])}")
        return prediction
    except requests.exceptions.RequestException as e:
        print(f"{test_name} failed: {e}")
        return None

def run_comprehensive_test():
    """Run a comprehensive test of the API."""
    print("Starting comprehensive API test...")
    
    # Test health check
    if not test_health_check():
        print("API is not healthy, stopping tests")
        return
    
    # Test model info
    test_model_info()
    
    # Load test data
    test_data = load_test_data()
    if test_data is None:
        return
    
    # Test with first 5 examples
    test_examples = test_data.head(5)
    
    print(f"\nTesting with {len(test_examples)} examples...")
    
    for i, (idx, row) in enumerate(test_examples.iterrows(), 1):
        print(f"\nExample {i}:")
        house_data = prepare_house_data(row)
        print(f"   House: {house_data['bedrooms']} bed, {house_data['bathrooms']} bath, "
              f"{house_data['sqft_living']} sqft, ZIP: {house_data['zipcode']}")
        
        # Test full prediction
        full_prediction = test_prediction_endpoint("predict", house_data, "Full prediction")
        
        # Test simple prediction
        simple_prediction = test_prediction_endpoint("predict_simple", house_data, "Simple prediction")
        
        if full_prediction and simple_prediction:
            price_diff = abs(full_prediction['prediction'] - simple_prediction['prediction'])
            price_diff_pct = (price_diff / full_prediction['prediction']) * 100
            print(f"   Price difference: ${price_diff:,.2f} ({price_diff_pct:.1f}%)")

def test_error_handling():
    """Test error handling with invalid data."""
    print("\nTesting error handling...")
    
    # Test with invalid data
    invalid_data = {
        "bedrooms": -1,  # Invalid: negative bedrooms
        "bathrooms": 15.0,  # Invalid: too many bathrooms
        "sqft_living": 50,  # Invalid: too small
        "sqft_lot": 100,
        "floors": 0.5,
        "sqft_above": 50,
        "sqft_basement": 0,
        "zipcode": "12345"
    }
    
    try:
        response = requests.post(API_ENDPOINTS["predict"], json=invalid_data)
        if response.status_code == 422:
            print("Validation error handling works correctly")
        else:
            print(f"Unexpected response for invalid data: {response.status_code}")
    except requests.exceptions.RequestException as e:
        print(f"Error handling test failed: {e}")

def test_performance():
    """Test API performance with multiple requests."""
    print("\nTesting performance...")
    
    test_data = load_test_data()
    if test_data is None:
        return
    
    # Test with 10 examples
    test_examples = test_data.head(10)
    start_time = time.time()
    
    successful_requests = 0
    for idx, row in test_examples.iterrows():
        try:
            house_data = prepare_house_data(row)
            response = requests.post(API_ENDPOINTS["predict"], json=house_data)
            if response.status_code == 200:
                successful_requests += 1
        except:
            pass
    
    end_time = time.time()
    total_time = end_time - start_time
    avg_time = total_time / len(test_examples)
    
    print(f"Performance test completed:")
    print(f"   Successful requests: {successful_requests}/{len(test_examples)}")
    print(f"   Total time: {total_time:.2f}s")
    print(f"   Average time per request: {avg_time:.3f}s")
    print(f"   Requests per second: {len(test_examples)/total_time:.1f}")

if __name__ == "__main__":
    print("Sound Realty API Test Suite")
    print("=" * 50)
    
    # Wait for API to be ready
    print("Waiting for API to be ready...")
    time.sleep(2)
    
    # Run tests
    run_comprehensive_test()
    test_error_handling()
    test_performance()
    
    print("\nTest suite completed!") 