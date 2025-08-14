#!/bin/bash

# Sound Realty Housing Price Prediction API - Deployment Script
# This script sets up and deploys the API service

set -e  # Exit on any error

echo "Sound Realty Housing Price Prediction API - Deployment"
echo "========================================================"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Docker is installed
check_docker() {
    print_status "Checking Docker installation..."
    if ! command -v docker &> /dev/null; then
        print_error "Docker is not installed. Please install Docker first."
        exit 1
    fi
    
    if ! command -v docker-compose &> /dev/null; then
        print_error "Docker Compose is not installed. Please install Docker Compose first."
        exit 1
    fi
    
    print_success "Docker and Docker Compose are installed"
}

# Check if required files exist
check_files() {
    print_status "Checking required files..."
    
    required_files=(
        "app.py"
        "requirements.txt"
        "Dockerfile"
        "docker-compose.yml"
        "data/kc_house_data.csv"
        "data/zipcode_demographics.csv"
        "data/future_unseen_examples.csv"
    )
    
    for file in "${required_files[@]}"; do
        if [[ ! -f "$file" ]]; then
            print_error "Required file not found: $file"
            exit 1
        fi
    done
    
    print_success "All required files found"
}

# Train the model if it doesn't exist
train_model() {
    print_status "Checking if model exists..."
    
    if [[ ! -f "model/model.pkl" ]] || [[ ! -f "model/model_features.json" ]]; then
        print_status "Model not found. Training new model..."
        
        # Check if conda environment exists
        if conda env list | grep -q "housing"; then
            print_status "Using existing conda environment"
        else
            print_status "Creating conda environment..."
            conda env create -f conda_environment.yml
        fi
        
        # Activate environment and train model
        print_status "Training model..."
        conda run -n housing python create_model.py
        
        if [[ -f "model/model.pkl" ]]; then
            print_success "Model trained successfully"
        else
            print_error "Model training failed"
            exit 1
        fi
    else
        print_success "Model already exists"
    fi
}

# Build and start Docker containers
deploy_docker() {
    print_status "Building and starting Docker containers..."
    
    # Stop any existing containers
    docker-compose down 2>/dev/null || true
    
    # Build and start
    docker-compose up --build -d
    
    # Wait for service to be ready
    print_status "Waiting for service to be ready..."
    sleep 10
    
    # Check if service is running
    if curl -f http://localhost:8000/health > /dev/null 2>&1; then
        print_success "API is running and healthy"
    else
        print_error "API is not responding. Check logs with: docker-compose logs"
        exit 1
    fi
}

# Run tests
run_tests() {
    print_status "Running API tests..."
    
    if python test_api.py; then
        print_success "All tests passed"
    else
        print_warning "Some tests failed. Check the output above."
    fi
}

# Show service information
show_info() {
    echo ""
    print_success "Deployment completed successfully!"
    echo ""
    echo "🌐 Service Information:"
    echo "   API URL: http://localhost:8000"
    echo "   Health Check: http://localhost:8000/health"
    echo "   API Docs: http://localhost:8000/docs"
    echo "   ReDoc: http://localhost:8000/redoc"
    echo ""
    echo "📋 Useful Commands:"
    echo "   View logs: docker-compose logs -f"
    echo "   Stop service: docker-compose down"
    echo "   Restart service: docker-compose restart"
    echo "   Scale service: docker-compose up --scale housing-api=3"
    echo ""
    echo "🧪 Test the API:"
    echo "   python test_api.py"
    echo ""
}

# Main deployment function
main() {
    echo "Starting deployment..."
    
    check_docker
    check_files
    train_model
    deploy_docker
    run_tests
    show_info
}

# Handle command line arguments
case "${1:-deploy}" in
    "deploy")
        main
        ;;
    "train")
        train_model
        ;;
    "test")
        run_tests
        ;;
    "stop")
        print_status "Stopping services..."
        docker-compose down
        print_success "Services stopped"
        ;;
    "logs")
        docker-compose logs -f
        ;;
    "restart")
        print_status "Restarting services..."
        docker-compose restart
        print_success "Services restarted"
        ;;
    "help"|"-h"|"--help")
        echo "Usage: $0 [command]"
        echo ""
        echo "Commands:"
        echo "  deploy   - Full deployment (default)"
        echo "  train    - Train the model only"
        echo "  test     - Run tests only"
        echo "  stop     - Stop all services"
        echo "  logs     - View service logs"
        echo "  restart  - Restart services"
        echo "  help     - Show this help message"
        ;;
    *)
        print_error "Unknown command: $1"
        echo "Use '$0 help' for usage information"
        exit 1
        ;;
esac 