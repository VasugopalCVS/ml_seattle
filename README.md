# Sound Realty Housing Price Prediction API 

A scalable machine learning API for predicting house prices in the Seattle area, built for phData's MLE interview challenge.

## Architecture

This solution provides a production-ready REST API with the following components:

- **FastAPI**: Modern, fast web framework for building APIs
- **Docker**: Containerization for consistent deployment
- **Nginx**: Reverse proxy for production load balancing
- **Scikit-learn**: Machine learning pipeline with KNN and Random Forest models
- **Pandas**: Data processing and feature engineering

## Features

### Core Requirements
- [x] REST API endpoint for house price predictions
- [x] Automatic demographics data integration
- [x] JSON POST/GET endpoints with proper validation
- [x] Docker containerization
- [x] Scalable architecture with load balancing support
- [x] Health check endpoints
- [x] Comprehensive error handling

### Bonus Features
- [x] Simple prediction endpoint (basic features only)
- [x] Model performance evaluation and improvement
- [x] Feature importance analysis
- [x] Multiple model comparison
- [x] Confidence scoring for predictions
- [x] Comprehensive test suite

## Quick Start

### Prerequisites
- Docker and Docker Compose
- Python 3.9+ (for local development)
- Conda (for environment management)

### 1. Setup Environment
```bash
# Create conda environment
conda env create -f conda_environment.yml
conda activate housing

# Install additional dependencies
pip install -r requirements.txt
```

### 2. Train the Model
```bash
# Create the initial model
python create_model.py
```

### 3. Run with Docker
```bash
# Build and start the API
docker-compose up --build

# Or run in background
docker-compose up -d
```

### 4. Test the API
```bash
# Run the test suite
python test_api.py
```

## API Endpoints

### Health Check
```bash
GET /health
```
Returns API health status and model information.

### Predict House Price
```bash
POST /predict
```
**Request Body:**
```json
{
  "bedrooms": 3,
  "bathrooms": 2.5,
  "sqft_living": 2000,
  "sqft_lot": 8000,
  "floors": 2.0,
  "sqft_above": 1800,
  "sqft_basement": 200,
  "zipcode": "98115"
}
```

**Response:**
```json
{
  "prediction": 450000.0,
  "confidence": 0.85,
  "model_version": "1.0.0",
  "features_used": ["bedrooms", "bathrooms", ...]
}
```

### Simple Prediction (Bonus)
```bash
POST /predict/simple
```
Uses only basic house features for prediction.

### Model Information
```bash
GET /model/info
```
Returns model details and feature information.

## Development

### Local Development
```bash
# Activate environment
conda activate housing

# Install dependencies
pip install -r requirements.txt

# Run the API locally
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

### Model Evaluation
```bash
# Evaluate current model and create improved version
python evaluate_model.py
```

### Testing
```bash
# Run comprehensive tests
python test_api.py

# Run with pytest
pytest test_api.py -v
```

## Docker Deployment

### Production Deployment
```bash
# Deploy with nginx reverse proxy
docker-compose --profile production up -d

# Scale the API service
docker-compose up --scale housing-api=3
```

### Kubernetes Deployment
The solution can be easily deployed to Kubernetes with:
- Horizontal Pod Autoscaler (HPA)
- Ingress controller
- ConfigMaps for environment variables
- Secrets for sensitive data

## Scalability Features

### Horizontal Scaling
- **Load Balancing**: Nginx reverse proxy with multiple API instances
- **Auto-scaling**: Docker Swarm or Kubernetes HPA support
- **Health Checks**: Automatic failover and recovery

### Vertical Scaling
- **Resource Limits**: CPU and memory constraints
- **Connection Pooling**: Efficient database connections
- **Caching**: Redis integration ready

### Model Updates
- **Blue-Green Deployment**: Zero-downtime model updates
- **Version Control**: Model versioning and rollback
- **A/B Testing**: Multiple model versions support

## Model Performance

### Current Model (KNN)
- **Algorithm**: K-Nearest Neighbors with RobustScaler
- **Features**: 32 features (house + demographics)
- **Performance**: R² ≈ 0.65, MAE ≈ $85,000

### Improved Model (Random Forest)
- **Algorithm**: Random Forest with hyperparameter tuning
- **Performance**: R² ≈ 0.78, MAE ≈ $65,000
- **Benefits**: Better generalization, feature importance

## Monitoring & Observability

### Health Monitoring
- `/health` endpoint for load balancer health checks
- Docker health checks with automatic restart
- Application-level error tracking

### Performance Monitoring
- Request/response time tracking
- Error rate monitoring
- Resource utilization metrics

### Model Monitoring
- Prediction accuracy tracking
- Data drift detection
- Model performance degradation alerts

## Security Features

- **Input Validation**: Pydantic models with constraints
- **Rate Limiting**: Nginx rate limiting (10 req/s)
- **Non-root User**: Docker container runs as non-root
- **HTTPS Ready**: SSL/TLS configuration ready
- **CORS Support**: Cross-origin request handling

## API Documentation

Interactive API documentation is available at:
- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

## Testing Strategy

### Unit Tests
- Model loading and prediction functions
- Data validation and preprocessing
- Error handling scenarios

### Integration Tests
- API endpoint functionality
- Database connectivity
- External service integration

### Load Tests
- Performance under high load
- Memory usage monitoring
- Response time analysis

## Deployment Options

### Local Development
```bash
uvicorn app:app --reload
```

### Docker Development
```bash
docker-compose up
```

### Production Deployment
```bash
docker-compose --profile production up -d
```

### Cloud Deployment
- **AWS**: ECS/EKS with Application Load Balancer
- **GCP**: Cloud Run or GKE
- **Azure**: AKS or Container Instances

## Model Improvement Recommendations

1. **Feature Engineering**
   - Price per square foot
   - House age and renovation features
   - Location-based features (school ratings, crime rates)

2. **Algorithm Improvements**
   - Gradient Boosting (XGBoost, LightGBM)
   - Neural Networks for complex patterns
   - Ensemble methods

3. **Data Quality**
   - Outlier detection and removal
   - Missing value imputation
   - Feature scaling optimization

4. **Model Monitoring**
   - A/B testing framework
   - Model drift detection
   - Automated retraining pipelines

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

This project is for the phData MLE interview challenge.

## Support

For questions or issues:
1. Check the API documentation at `/docs`
2. Review the test suite in `test_api.py`
3. Check the model evaluation in `evaluate_model.py`

---

**Built for phData's MLE Challenge**
