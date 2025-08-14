#!/usr/bin/env python3
"""
Model evaluation script for the Sound Realty housing price prediction model.
This script evaluates the current model's performance and suggests improvements.
"""

import json
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Any

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsRegressor

def load_data() -> Tuple[pd.DataFrame, pd.Series]:
    """Load and prepare the training data."""
    print("Loading training data...")
    
    # Load house sales data
    sales_data = pd.read_csv("data/kc_house_data.csv", 
                            usecols=['price', 'bedrooms', 'bathrooms', 'sqft_living', 
                                   'sqft_lot', 'floors', 'sqft_above', 'sqft_basement', 'zipcode'],
                            dtype={'zipcode': str})
    
    # Load demographics data
    demographics = pd.read_csv("data/zipcode_demographics.csv", dtype={'zipcode': str})
    
    # Merge data
    merged_data = sales_data.merge(demographics, how="left", on="zipcode").drop(columns="zipcode")
    
    # Separate features and target
    y = merged_data.pop('price')
    X = merged_data
    
    print(f"Loaded {len(X)} samples with {len(X.columns)} features")
    return X, y

def load_current_model() -> Pipeline:
    """Load the current trained model."""
    print("Loading current model...")
    
    model_path = Path("model/model.pkl")
    if not model_path.exists():
        raise FileNotFoundError("Model file not found. Please run create_model.py first.")
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    print("Current model loaded successfully")
    return model

def evaluate_model(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
    """Evaluate model performance using cross-validation."""
    print("Evaluating model performance...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
    
    # Test set predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    metrics = {
        'r2_score': r2_score(y_test, y_pred),
        'mean_absolute_error': mean_absolute_error(y_test, y_pred),
        'root_mean_squared_error': np.sqrt(mean_squared_error(y_test, y_pred)),
        'mean_absolute_percentage_error': np.mean(np.abs((y_test - y_pred) / y_test)) * 100,
        'cv_r2_mean': cv_scores.mean(),
        'cv_r2_std': cv_scores.std()
    }
    
    print(f"Model evaluation completed:")
    print(f"   R² Score: {metrics['r2_score']:.4f}")
    print(f"   MAE: ${metrics['mean_absolute_error']:,.2f}")
    print(f"   RMSE: ${metrics['root_mean_squared_error']:,.2f}")
    print(f"   MAPE: {metrics['mean_absolute_percentage_error']:.2f}%")
    print(f"   CV R² (mean ± std): {metrics['cv_r2_mean']:.4f} ± {metrics['cv_r2_std']:.4f}")
    
    return metrics

def analyze_feature_importance(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Analyze feature importance using Random Forest."""
    print("Analyzing feature importance...")
    
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X, y)
    
    # Create feature importance DataFrame
    importance_df = pd.DataFrame({
        'feature': X.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("Top 10 most important features:")
    for i, (_, row) in enumerate(importance_df.head(10).iterrows(), 1):
        print(f"   {i:2d}. {row['feature']}: {row['importance']:.4f}")
    
    return importance_df

def compare_models(X: pd.DataFrame, y: pd.Series) -> Dict[str, Dict[str, float]]:
    """Compare different model algorithms."""
    print("Comparing different model algorithms...")
    
    models = {
        'Current KNN': Pipeline([
            ('scaler', RobustScaler()),
            ('knn', KNeighborsRegressor())
        ]),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Lasso Regression': Lasso(alpha=0.1)
    }
    
    results = {}
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    for name, model in models.items():
        print(f"   Testing {name}...")
        
        # Train and predict
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        results[name] = {
            'r2_score': r2_score(y_test, y_pred),
            'mae': mean_absolute_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred))
        }
    
    # Print comparison
    print("\nModel Comparison:")
    print(f"{'Model':<20} {'R² Score':<10} {'MAE':<15} {'RMSE':<15}")
    print("-" * 60)
    
    for name, metrics in results.items():
        print(f"{name:<20} {metrics['r2_score']:<10.4f} "
              f"${metrics['mae']:<14,.0f} ${metrics['rmse']:<14,.0f}")
    
    return results

def suggest_improvements(current_metrics: Dict[str, float], 
                        feature_importance: pd.DataFrame,
                        model_comparison: Dict[str, Dict[str, float]]) -> None:
    """Suggest model improvements based on analysis."""
    print("\nModel Improvement Suggestions:")
    print("=" * 50)
    
    # Analyze current model performance
    if current_metrics['r2_score'] < 0.7:
        print("Current model has low R² score. Consider:")
        print("   - Using a more sophisticated algorithm (Random Forest, Gradient Boosting)")
        print("   - Adding more features or feature engineering")
        print("   - Collecting more training data")
    
    if current_metrics['mean_absolute_percentage_error'] > 20:
        print("High prediction error. Consider:")
        print("   - Feature scaling/normalization")
        print("   - Outlier detection and removal")
        print("   - Ensemble methods")
    
    # Feature importance insights
    top_features = feature_importance.head(5)['feature'].tolist()
    print(f"\nFocus on these top features for improvements:")
    for i, feature in enumerate(top_features, 1):
        print(f"   {i}. {feature}")
    
    # Model comparison insights
    best_model = max(model_comparison.items(), key=lambda x: x[1]['r2_score'])
    if best_model[0] != 'Current KNN':
        print(f"\nBest performing model: {best_model[0]} (R²: {best_model[1]['r2_score']:.4f})")
        print("   Consider replacing the current KNN model with this algorithm")
    
    # General recommendations
    print("\nGeneral Recommendations:")
    print("   1. Implement feature engineering (e.g., price per sqft, age of house)")
    print("   2. Add more relevant features (school ratings, crime rates, etc.)")
    print("   3. Handle outliers and missing values more robustly")
    print("   4. Use ensemble methods for better generalization")
    print("   5. Implement model versioning and A/B testing")
    print("   6. Add model monitoring and retraining pipelines")

def create_improved_model(X: pd.DataFrame, y: pd.Series) -> Pipeline:
    """Create an improved model based on analysis."""
    print("\nCreating improved model...")
    
    # Use the best performing algorithm from comparison
    improved_model = Pipeline([
        ('scaler', RobustScaler()),
        ('regressor', RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        ))
    ])
    
    # Train the improved model
    improved_model.fit(X, y)
    
    print("Improved model created successfully")
    return improved_model

def main():
    """Main evaluation function."""
    print("Sound Realty Model Evaluation")
    print("=" * 50)
    
    try:
        # Load data
        X, y = load_data()
        
        # Load current model
        current_model = load_current_model()
        
        # Evaluate current model
        current_metrics = evaluate_model(current_model, X, y)
        
        # Analyze feature importance
        feature_importance = analyze_feature_importance(X, y)
        
        # Compare different models
        model_comparison = compare_models(X, y)
        
        # Suggest improvements
        suggest_improvements(current_metrics, feature_importance, model_comparison)
        
        # Create improved model
        improved_model = create_improved_model(X, y)
        
        # Evaluate improved model
        print("\nEvaluating improved model...")
        improved_metrics = evaluate_model(improved_model, X, y)
        
        # Compare improvements
        print("\nImprovement Summary:")
        print(f"   R² Score: {current_metrics['r2_score']:.4f} → {improved_metrics['r2_score']:.4f}")
        print(f"   MAE: ${current_metrics['mean_absolute_error']:,.0f} → ${improved_metrics['mean_absolute_error']:,.0f}")
        print(f"   RMSE: ${current_metrics['root_mean_squared_error']:,.0f} → ${improved_metrics['root_mean_squared_error']:,.0f}")
        
        # Save improved model
        print("\nSaving improved model...")
        with open("model/improved_model.pkl", "wb") as f:
            pickle.dump(improved_model, f)
        
        # Save feature importance
        feature_importance.to_csv("model/feature_importance.csv", index=False)
        
        print("Evaluation completed successfully!")
        
    except Exception as e:
        print(f"Evaluation failed: {str(e)}")

if __name__ == "__main__":
    main() 