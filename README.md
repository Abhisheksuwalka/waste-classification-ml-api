# Waste Classification ML API

Multi-model waste classification API featuring ResNet50, YOLO, and custom CNN architectures for automated waste detection and sorting.

## Overview

An end-to-end machine learning project that classifies waste images into 34 categories using three different deep learning models. Built with FastAPI backend, includes a web interface for easy testing, and provides REST API endpoints for integration.

## Features

- **Multi-Model Architecture**: Compare predictions from three different models
  - Custom CNN (7.88 MB, 68.6% accuracy)
  - ResNet50 (92.05 MB, 82.1% accuracy)
  - YOLOv8n-cls (5.9 MB, 88.1% accuracy)
- **FastAPI Backend**: High-performance REST API with automatic documentation
- **Web Interface**: User-friendly frontend for image upload and prediction
- **Docker Support**: Containerized deployment
- **Production Ready**: Structured codebase with proper separation of concerns

## Dataset

**Total Images**: 19,235 images across 34 waste categories

| Category | Count | Category | Count |
|----------|-------|----------|-------|
| nailpolishbottle | 986 | leftovers | 930 |
| penholder | 882 | battery | 839 |
| watermelonrind | 810 | newspaper | 763 |
| XLight | 755 | plasticene | 755 |
| plasticbag | 751 | pesticidebottle | 737 |
| bread | 732 | tabletcapsule | 701 |
| thermometer | 700 | leaflet | 683 |
| bulb | 681 | bowlsanddishes | 610 |
| facialmask | 601 | cans | 595 |
| diapers | 567 | medicinebottle | 526 |
| napkin | 442 | rag | 440 |
| glassbottle | 422 | toothbrush | 361 |
| bandaid | 292 | toothpastetube | 252 |
| chopsticks | 195 | nut | 192 |
| plasticbottle | 184 | carton | 173 |
| milkbox | 128 | toothpick | 98 |
| cigarettebutt | 54 | traditionalChinesemedicine | 35 |

## Model Performance

### Custom CNN
- **Architecture**: 5 Conv2D layers with MaxPooling and Dropout
- **Parameters**: 1.85M trainable (7.88 MB)
- **Test Accuracy**: 68.62%
- **Training**: 34 epochs with early stopping

### ResNet50
- **Architecture**: Transfer learning with ResNet50 base
- **Parameters**: 24.1M total, 537K trainable (92.05 MB)
- **Test Accuracy**: 82.09%
- **Training**: 48 epochs

### YOLOv8n-cls
- **Architecture**: YOLOv8 Nano Classification
- **Parameters**: 1.48M (5.9 MB)
- **Top-1 Accuracy**: 88.13%
- **Top-5 Accuracy**: 98.54%
- **Speed**: 1.0ms inference per image

## Project Structure

```
.
├── backend/                    # FastAPI application
│   └── app/
│       ├── main.py            # API routes and endpoints
│       ├── models/            # Model loading logic
│       ├── routes/            # API route handlers
│       └── utils/             # Helper functions
├── frontend/                   # Web interface
│   ├── static/                # CSS, JS, images
│   └── templates/             # HTML templates
├── model_building/            # ML development
│   ├── data/                  # Dataset (raw & processed)
│   ├── models/                # Saved model weights
│   ├── notebooks/             # Jupyter notebooks
│   ├── scripts/               # Training scripts
│   └── visualizations/        # EDA and results
├── Dockerfile                 # Container configuration
├── requirements.txt           # Python dependencies
└── run.py                     # Application entry point
```

## Installation

### Prerequisites
- Python 3.10+
- pip or uv package manager
- (Optional) Docker

### Local Setup

1. **Clone the repository**
```
git clone <your-repo-url>
cd waste-detection-ml-project
```

2. **Create virtual environment**
```
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. **Install dependencies**
```
pip install -r requirements.txt
```

4. **Download model weights**
Place trained models in `model_building/models/saved_models/`:
- `cnn_model_best.h5`
- `resnet50_model_best.h5`
- `yolov8_best.pt`
- Corresponding `*_class_indices.json` files

5. **Run the application**
```
python run.py
```

Access the application at `http://localhost:8000`

### Docker Setup

```
# Build image
docker build -t waste-classifier .

# Run container
docker run -p 8000:8000 waste-classifier
```

## API Usage

### Endpoints

**POST `/predict`** - Single model prediction
```
curl -X POST "http://localhost:8000/predict" \
  -F "file=@waste_image.jpg" \
  -F "model=yolo"
```

**POST `/predict/all`** - Multi-model prediction
```
curl -X POST "http://localhost:8000/predict/all" \
  -F "file=@waste_image.jpg"
```

**GET `/docs`** - Interactive API documentation

### Response Format
```
{
  "model": "yolo",
  "predicted_class": "plasticbottle",
  "confidence": 0.95,
  "top_5_predictions": [
    {"class": "plasticbottle", "confidence": 0.95},
    {"class": "glassbottle", "confidence": 0.03},
    ...
  ]
}
```

## Training

All training notebooks are in `model_building/notebooks/`:

- `train_cnn_h5.ipynb` - Custom CNN training
- `train_resnet50.ipynb` - ResNet50 transfer learning
- `train_yolov8.ipynb` - YOLOv8 classification training

## Technologies Used

- **Deep Learning**: TensorFlow/Keras 2.20, PyTorch 2.9, Ultralytics YOLO
- **Backend**: FastAPI, Uvicorn
- **Frontend**: HTML/CSS/JavaScript
- **Data Processing**: NumPy, Pandas, OpenCV
- **Visualization**: Matplotlib, Seaborn
- **Deployment**: Docker

## Results Summary

| Model | Size | Accuracy | Speed | Best For |
|-------|------|----------|-------|----------|
| YOLOv8n | 5.9 MB | 88.1% | Fastest | Production deployment |
| ResNet50 | 92 MB | 82.1% | Medium | High accuracy needed |
| Custom CNN | 7.9 MB | 68.6% | Fast | Resource-constrained |

## Future Improvements

- [ ] Add model ensemble predictions
- [ ] Implement caching for faster inference
- [ ] Add batch processing endpoint
- [ ] Deploy to cloud (AWS/GCP/Azure)
- [ ] Add mobile app integration
- [ ] Implement A/B testing for models

## License

This project is licensed under the [MIT License](https://opensource.org/licenses/MIT).


## Acknowledgments

- Dataset: [Specify dataset source if public]
- Pre-trained models: ImageNet, COCO dataset
- Ultralytics YOLOv8 framework

## Contact

Abhishek Suwalka

---

**Note**: Model weights are not included in the repository due to size. Download them.