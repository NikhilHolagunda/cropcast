# CropCast — AI-Powered Crop Prediction System

An end-to-end machine learning system that predicts the best crop to grow based on soil and weather conditions. Built with **Scikit-learn**, **FastAPI**, and **React**.

## What It Does

CropCast takes 7 soil and weather parameters — nitrogen, phosphorus, potassium, temperature, humidity, pH, and rainfall — and recommends the optimal crop from 22 categories with **98.6% accuracy**.

This is a full-stack ML application with:
- A trained Random Forest model on 2,200 agricultural samples
- A production REST API with prediction endpoints
- An interactive web dashboard with visualizations
- Docker deployment in one command

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                    React Frontend                    │
│  Prediction Form → Results → Charts → Metrics       │
└──────────────────────┬──────────────────────────────┘
                       │ REST API
┌──────────────────────▼──────────────────────────────┐
│                  FastAPI Backend                      │
│  /predict  /metadata  /health                        │
└──────────────────────┬──────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────┐
│              ML Pipeline (Scikit-learn)               │
│  Data → Preprocess → Train → Evaluate → Serve       │
│  Random Forest · 100 trees · 98.6% accuracy          │
└─────────────────────────────────────────────────────┘
```

## Model Performance

| Metric | Value |
|--------|-------|
| **Accuracy** | 98.6% |
| **Algorithm** | Random Forest (100 estimators) |
| **Training Samples** | 1,760 |
| **Test Samples** | 440 |
| **Crops Supported** | 22 |
| **Features** | 7 |

### Feature Importance
| Feature | Importance |
|---------|-----------|
| Rainfall | 19.4% |
| Potassium | 18.0% |
| Phosphorus | 18.0% |
| Humidity | 17.8% |
| Nitrogen | 15.3% |
| Temperature | 7.8% |
| pH | 3.8% |

## Start here (Windows, one click)

Live demo: https://cropcast-app-two.vercel.app

1. Install and open [Docker Desktop](https://www.docker.com/products/docker-desktop/).
2. Double-click **`Start CropCast.bat`**. The first start takes a few minutes (it trains the model).
3. Your browser opens http://localhost:5173.
4. When you are done, double-click **`Stop CropCast.bat`**.

## Tests

Every push and pull request runs the API tests (health, metadata, predictions on known rows, input
checks) and the frontend lint and build on GitHub Actions. To run the API tests yourself:

```bash
cd backend
pip install -r requirements-dev.txt
python -m pytest
```

## Quick Start

### Option 1: Docker (Recommended)
```bash
docker build -t cropcast .
docker run -p 8000:8000 cropcast
```

### Option 2: Manual Setup
```bash
# Install dependencies
pip install -r backend/requirements.txt

# Generate dataset & train model
python data/generate_dataset.py
python backend/train_model.py

# Start API server
uvicorn backend.main:app --reload --port 8000
```

API will be available at `http://localhost:8000`

### API Usage
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "nitrogen": 90,
    "phosphorus": 42,
    "potassium": 43,
    "temperature": 25,
    "humidity": 82,
    "ph": 6.5,
    "rainfall": 200
  }'
```

Response:
```json
{
  "predicted_crop": "Rice",
  "confidence": 0.97,
  "top_3": [
    {"crop": "Rice", "confidence": 0.97},
    {"crop": "Jute", "confidence": 0.02},
    {"crop": "Coconut", "confidence": 0.01}
  ]
}
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| **ML** | Python, Scikit-learn, Pandas, NumPy |
| **API** | FastAPI, Uvicorn, Pydantic |
| **Frontend** | React, Recharts |
| **DevOps** | Docker, GitHub Actions |

## Project Structure

```
cropcast/
├── backend/
│   ├── main.py              # FastAPI application
│   ├── train_model.py        # ML training pipeline
│   ├── requirements.txt
│   └── model/
│       ├── crop_model.pkl    # Trained model
│       ├── label_encoder.pkl # Label encoder
│       └── metadata.json     # Model metrics
├── data/
│   ├── generate_dataset.py   # Dataset generator
│   └── crop_data.csv         # Training data
├── frontend/
│   └── cropcast.jsx          # React dashboard
├── Dockerfile
└── README.md
```

## What This Project Proves

- **End-to-end ML skills**: Data → preprocessing → model training → evaluation → deployment
- **API design**: Clean REST endpoints with proper validation and error handling
- **Data visualization**: Interactive charts showing model performance and feature analysis
- **Production mindset**: Docker, proper project structure, comprehensive documentation

## Author

**Nikhil Holagunda**
- Portfolio: [nikhilholagunda.com](https://nikhilholagunda.com)
- LinkedIn: [linkedin.com/in/nikhilholagunda](https://linkedin.com/in/nikhilholagunda)
- GitHub: [github.com/NikhilHolagunda](https://github.com/NikhilHolagunda)

---

*Built as part of a portfolio project demonstrating ML engineering capabilities. Dataset is synthetically generated based on realistic agricultural parameter ranges for Indian crop cultivation.*
