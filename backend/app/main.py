"""
Multi-Model Waste Classification API - Keras 2 & 3 Compatible
Works with TensorFlow 2.15 (Keras 2) through 2.20+ (Keras 3)
"""

from fastapi import FastAPI, File, UploadFile, Request, Query, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from PIL import Image
import io
from pathlib import Path
import json
import logging
from typing import Optional, Dict, List, Tuple, Any
from datetime import datetime
import hashlib
import time
from enum import Enum
import os

try:
    import tensorflow as tf
    TF_AVAILABLE = True
    TF_VERSION = tuple(map(int, tf.__version__.split('.')[:2]))
    IS_KERAS3 = TF_VERSION >= (2, 16)  # Keras 3 starts around TF 2.16
    
    # Monkey-patch for legacy InputLayer batch_shape compatibility
    if hasattr(tf.keras.layers, 'InputLayer'):
        original_init = tf.keras.layers.InputLayer.__init__
        def patched_init(self, *args, **kwargs):
            if 'batch_shape' in kwargs:
                kwargs['batch_input_shape'] = kwargs.pop('batch_shape')
            return original_init(self, *args, **kwargs)
        tf.keras.layers.InputLayer.__init__ = patched_init
    
    logger_tf = logging.getLogger(__name__)
    logger_tf.info(f"TensorFlow {tf.__version__} available (Keras {'3' if IS_KERAS3 else '2'})")
except ImportError:
    TF_AVAILABLE = False
    IS_KERAS3 = False
    logger_tf = logging.getLogger(__name__)
    logger_tf.warning("TensorFlow not available")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI
app = FastAPI(
    title="Multi-Model Waste Detection API",
    description="ML-powered waste classification (Keras 2 & 3 compatible)",
    version="4.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Path setup
BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = BASE_DIR / "model_building" / "saved_models"
FRONTEND_DIR = BASE_DIR / "frontend"

# Mount static files
try:
    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR / "static")), name="static")
        templates = Jinja2Templates(directory=str(FRONTEND_DIR / "templates"))
        logger.info("✓ Static files and templates mounted")
    else:
        logger.warning(f"Frontend directory not found: {FRONTEND_DIR}")
        templates = None
except Exception as e:
    logger.error(f"Failed to mount static files: {e}")
    templates = None

# Model format enum
class ModelFormat(str, Enum):
    H5 = "h5"
    KERAS = "keras"  # Keras 3 native format
    SAVEDMODEL = "savedmodel"
    TFLITE = "tflite"
    PYTORCH = "pytorch"

# Global registries
DISCOVERED_MODELS = {}
loaded_models = {}
prediction_cache = {}

class UniversalModelLoader:
    """Loads models with Keras 2/3 compatibility"""
    
    def __init__(self, model_info: Dict, model_name: str):
        self.model_name = model_name
        self.model_info = model_info
        self.model = None
        self.format_used = None
        self.class_indices = self._load_class_indices()
        
        # Priority order (prefer .keras if available)
        priority_order = [
            ModelFormat.KERAS,  # Keras 3 native
            ModelFormat.H5,
            ModelFormat.SAVEDMODEL,
            ModelFormat.TFLITE,
            ModelFormat.PYTORCH
        ]
        
        for fmt in priority_order:
            if fmt in model_info["working_formats"]:
                try:
                    format_info = model_info["formats"][fmt]
                    self.model = self._load_format(fmt, format_info["path"])
                    self.format_used = fmt
                    logger.info(f"✓ Loaded {model_name} using {fmt.value} format ({format_info['variation']})")
                    break
                except Exception as e:
                    logger.warning(f"Failed to load {fmt.value}: {e}")
        
        if self.model is None:
            raise RuntimeError(f"Could not load {model_name} in any format")
    
    def _load_class_indices(self) -> Dict:
        indices_path = self.model_info.get("class_indices")
        if indices_path and indices_path.exists():
            try:
                with open(indices_path, 'r') as f:
                    indices = json.load(f)
                    return {v: k for k, v in indices.items()}
            except Exception as e:
                logger.error(f"Failed to load class indices: {e}")
        
        # Default classes for waste classification (assuming 6 common classes; fallback to generic if mismatch)
        if "yolo" in self.model_name.lower():
            return {}  # YOLO uses internal names
        
        default_classes = {
            0: "trash",
            1: "plastic",
            2: "paper",
            3: "cardboard",
            4: "metal",
            5: "glass"
        }
        return default_classes
    
    def _load_format(self, fmt: ModelFormat, path: Path) -> Any:
        # if fmt == ModelFormat.KERAS:
        #     return tf.keras.models.load_model(path, compile=False)
        
        # elif fmt == ModelFormat.H5:
        #     return tf.keras.models.load_model(path, compile=False)
        
        if fmt == ModelFormat.KERAS or fmt == ModelFormat.H5:
            # Add custom object scope for DTypePolicy compatibility
            import tensorflow as tf
            
            # For Keras 2 models loaded in Keras 3 environment
            custom_objects = {
                'DTypePolicy': tf.keras.mixed_precision.Policy
            }
            
            try:
                return tf.keras.models.load_model(
                    path, 
                    compile=False,
                    custom_objects=custom_objects
                )
            except Exception as e:
                logger.warning(f"Failed with custom_objects, trying safe_mode: {e}")
                # Fallback: Try loading with safe_mode (Keras 3 feature)
                return tf.keras.models.load_model(
                    path,
                    compile=False,
                    safe_mode=False  # Disable strict checking
                )
        
        elif fmt == ModelFormat.SAVEDMODEL:
            if IS_KERAS3:
                # Keras 3: Use TFSMLayer
                from keras.layers import TFSMLayer
                tfsm_layer = TFSMLayer(str(path), call_endpoint='serving_default')
                
                # Wrap for consistent interface
                class SavedModelWrapper:
                    def __init__(self, layer):
                        self.layer = layer
                    
                    def predict(self, x, verbose=0):
                        result = self.layer(tf.constant(x))
                        if isinstance(result, dict):
                            for key in ['output_0', 'dense', 'predictions', 'output']:
                                if key in result:
                                    return result[key].numpy()
                            return list(result.values())[0].numpy()
                        return result.numpy()
                
                return SavedModelWrapper(tfsm_layer)
            else:
                # Keras 2: Use saved_model.load
                loaded = tf.saved_model.load(str(path))
                if hasattr(loaded, 'signatures'):
                    return loaded.signatures.get('serving_default', loaded)
                return loaded
        
        elif fmt == ModelFormat.TFLITE:
            interpreter = tf.lite.Interpreter(model_path=str(path))
            interpreter.allocate_tensors()
            return {
                'interpreter': interpreter,
                'input_details': interpreter.get_input_details(),
                'output_details': interpreter.get_output_details()
            }
        
        elif fmt == ModelFormat.PYTORCH:
            # Headless environment setup
            os.environ['QT_QPA_PLATFORM'] = 'offscreen'
            os.environ['OPENCV_VIDEOIO_PRIORITY_MSMF'] = '0'
            try:
                from ultralytics import YOLO
                return YOLO(str(path))
            except Exception as e:
                raise RuntimeError(f"YOLO load error: {str(e)} (Install libgl1-mesa-glx in Docker for headless support)")
        
        raise ValueError(f"Unsupported format: {fmt}")
    
    def predict(self, image_array: np.ndarray) -> np.ndarray:
        if self.format_used in [ModelFormat.H5, ModelFormat.KERAS]:
            predictions = self.model.predict(image_array, verbose=0)
            return predictions[0]
        
        elif self.format_used == ModelFormat.SAVEDMODEL:
            if IS_KERAS3:
                # Wrapper handles this
                return self.model.predict(image_array)[0]
            else:
                # Keras 2
                if callable(self.model):
                    result = self.model(tf.constant(image_array))
                    if isinstance(result, dict):
                        for key in ['output_0', 'predictions', 'dense', 'output']:
                            if key in result:
                                return result[key].numpy()[0]
                        return list(result.values())[0].numpy()[0]
                    return result.numpy()[0]
                raise RuntimeError("SavedModel not callable")
        
        elif self.format_used == ModelFormat.TFLITE:
            interpreter = self.model['interpreter']
            input_details = self.model['input_details']
            output_details = self.model['output_details']
            
            input_dtype = input_details[0]['dtype']
            if input_dtype != image_array.dtype:
                image_array = image_array.astype(input_dtype)
            
            interpreter.set_tensor(input_details[0]['index'], image_array)
            interpreter.invoke()
            predictions = interpreter.get_tensor(output_details[0]['index'])
            return predictions[0]
        
        elif self.format_used == ModelFormat.PYTORCH:
            raise NotImplementedError("YOLO predictions are handled separately in the endpoint (pass PIL Image, not array)")
        
        raise ValueError(f"Cannot predict with format: {self.format_used}")


def preprocess_image(image: Image.Image, target_size: Tuple[int, int]) -> np.ndarray:
    image = image.convert('RGB')
    image = image.resize(target_size, Image.Resampling.LANCZOS)
    img_array = np.array(image, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def get_cache_key(file_content: bytes, model_name: str) -> str:
    hasher = hashlib.md5()
    hasher.update(file_content)
    hasher.update(model_name.encode())
    return hasher.hexdigest()


def get_model(model_name: str) -> UniversalModelLoader:
    if model_name not in DISCOVERED_MODELS:
        available = [name for name, info in DISCOVERED_MODELS.items() if info["working_formats"]]
        raise ValueError(f"Model '{model_name}' not found. Available: {available}")
    
    if model_name in loaded_models:
        return loaded_models[model_name]
    
    model_info = DISCOVERED_MODELS[model_name]
    if not model_info["working_formats"]:
        available = [name for name, info in DISCOVERED_MODELS.items() if info["working_formats"]]
        raise RuntimeError(f"No working formats for {model_name}. Available: {available}")
    
    loader = UniversalModelLoader(model_info, model_name)
    loaded_models[model_name] = loader
    return loader


@app.on_event("startup")
async def startup_event():
    global DISCOVERED_MODELS
    
    logger.info("🚀 Starting Multi-Model Waste Detection API...")
    logger.info(f"Keras version: {'3' if IS_KERAS3 else '2'}")
    
    if not MODELS_DIR.exists():
        logger.error(f"Models directory not found: {MODELS_DIR}")
        return
    
    # Hardcoded models for seamless operation with available files
    DISCOVERED_MODELS = {
        "cnn": {
            "formats": {
                ModelFormat.H5: {
                    "path": MODELS_DIR / "cnn_model_best.h5",
                    "variation": "cnn_model_best",
                    "valid": (MODELS_DIR / "cnn_model_best.h5").exists(),
                    "error": None if (MODELS_DIR / "cnn_model_best.h5").exists() else "File not found"
                }
            },
            "working_formats": [ModelFormat.H5] if (MODELS_DIR / "cnn_model_best.h5").exists() else [],
            "class_indices": None,
            "description": "CNN Classifier",
            "input_size": (224, 224)
        },
        "resnet50": {
            "formats": {
                ModelFormat.H5: {
                    "path": MODELS_DIR / "resnet50_model_best.h5",
                    "variation": "resnet50_model_best",
                    "valid": (MODELS_DIR / "resnet50_model_best.h5").exists(),
                    "error": None if (MODELS_DIR / "resnet50_model_best.h5").exists() else "File not found"
                }
            },
            "working_formats": [ModelFormat.H5] if (MODELS_DIR / "resnet50_model_best.h5").exists() else [],
            "class_indices": None,
            "description": "ResNet50 Transfer Learning",
            "input_size": (224, 224)
        },
        "yolo": {
            "formats": {
                ModelFormat.PYTORCH: {
                    "path": MODELS_DIR / "yolov8_best.pt",
                    "variation": "yolov8_best",
                    "valid": (MODELS_DIR / "yolov8_best.pt").exists(),
                    "error": None if (MODELS_DIR / "yolov8_best.pt").exists() else "File not found"
                }
            },
            "working_formats": [ModelFormat.PYTORCH] if (MODELS_DIR / "yolov8_best.pt").exists() else [],
            "class_indices": None,
            "description": "YOLOv8 Object Detection",
            "input_size": (640, 640)
        }
    }
    
    # Validate models by attempting to load them
    for model_name, model_info in list(DISCOVERED_MODELS.items()):
        if model_info["working_formats"]:
            try:
                # Temporarily create loader without storing
                loader = UniversalModelLoader(model_info, model_name)
                # If successful, don't store yet; just validate
                logger.info(f"✓ Validated {model_name}: load successful")
            except Exception as e:
                logger.warning(f"✗ Validation failed for {model_name}: {str(e)}")
                # Mark as invalid
                for fmt in model_info["working_formats"]:
                    model_info["formats"][fmt]["valid"] = False
                    model_info["formats"][fmt]["error"] = str(e)
                model_info["working_formats"] = []
                if model_name in loaded_models:
                    del loaded_models[model_name]
    
    # Log discovered models
    available_count = len([k for k, v in DISCOVERED_MODELS.items() if v['working_formats']])
    logger.info(f"✓ Hardcoded models configured: {available_count} available")
    for name, info in DISCOVERED_MODELS.items():
        if info["working_formats"]:
            logger.info(f"  • {name}: {info['description']}")
        else:
            logger.warning(f"  • {name}: No valid files or load failed")
    
    if available_count == 0:
        logger.error("No valid models found!")
        return
    
    # Preload first available model (prefer CNN if available)
    preload_candidates = ["cnn", "resnet50", "yolo"]
    for model_name in preload_candidates:
        if model_name in DISCOVERED_MODELS and DISCOVERED_MODELS[model_name]["working_formats"]:
            try:
                get_model(model_name)
                logger.info(f"✓ Preloaded model: {model_name}")
                break
            except Exception as e:
                logger.warning(f"Failed to preload {model_name}: {e}")


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    if templates is None:
        return HTMLResponse("""
        <html><body>
        <h1>Waste Detection API</h1>
        <p>API endpoints:</p>
        <ul>
            <li><a href="/api/docs">API Documentation</a></li>
            <li><a href="/api/models">List Models</a></li>
            <li><a href="/health">Health Check</a></li>
        </ul>
        </body></html>
        """)
    
    return templates.TemplateResponse("index.html", {
        "request": request,
        "models": DISCOVERED_MODELS
    })


@app.get("/about", response_class=HTMLResponse)
async def about(request: Request):
    if templates is None:
        return HTMLResponse("<html><body><h1>About</h1></body></html>")
    return templates.TemplateResponse("about.html", {"request": request})


@app.get("/health")
async def health_check():
    model_status = {}
    for name, info in DISCOVERED_MODELS.items():
        model_status[name] = {
            "available": len(info["working_formats"]) > 0,
            "loaded": name in loaded_models,
            "formats": {
                fmt.value: data["valid"]
                for fmt, data in info["formats"].items()
            }
        }
    
    return {
        "status": "healthy" if DISCOVERED_MODELS and any(info["working_formats"] for info in DISCOVERED_MODELS.values()) else "no_models",
        "timestamp": datetime.utcnow().isoformat(),
        "tensorflow_version": tf.__version__ if TF_AVAILABLE else None,
        "keras_version": "3" if IS_KERAS3 else "2",
        "models": model_status,
        "total_discovered": len(DISCOVERED_MODELS),
        "total_loaded": len(loaded_models)
    }


@app.get("/api/models")
async def list_models():
    models_list = []
    for name, info in DISCOVERED_MODELS.items():
        if info["working_formats"]:
            models_list.append({
                "id": name,
                "name": name,
                "description": info["description"],
                "formats": [fmt.value for fmt in info["working_formats"]],
                "available": True,
                "input_size": info["input_size"],
                "has_class_indices": info["class_indices"] is not None
            })
    
    models_list.sort(key=lambda x: x['id'])
    return {"models": models_list, "count": len(models_list)}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model_name: str = Query(..., description="Model to use"),
    use_cache: bool = Query(False, description="Enable caching")
):
    start_time = time.time()
    
    try:
        if not file.content_type or not file.content_type.startswith('image/'):
            raise HTTPException(400, "File must be an image")
        
        contents = await file.read()
        
        if len(contents) == 0:
            raise HTTPException(400, "Empty file uploaded")
        
        if use_cache:
            cache_key = get_cache_key(contents, model_name)
            if cache_key in prediction_cache:
                cached = prediction_cache[cache_key].copy()
                cached['from_cache'] = True
                return JSONResponse(cached)
        
        try:
            image = Image.open(io.BytesIO(contents))
        except Exception as e:
            raise HTTPException(400, f"Invalid image file: {str(e)}")
        
        # Check availability before loading
        available_models = [name for name, info in DISCOVERED_MODELS.items() if info["working_formats"]]
        if model_name not in available_models:
            raise ValueError(f"Model '{model_name}' not available (loading failed). Available: {available_models}")
        
        model_loader = get_model(model_name)
        model_info = DISCOVERED_MODELS[model_name]
        
        if model_loader.format_used == ModelFormat.PYTORCH:
            results = model_loader.model(image, verbose=False)
            
            if len(results) == 0 or not results[0].boxes or len(results[0].boxes) == 0:
                result = {
                    "success": True,
                    "model_used": model_name,
                    "model_type": "yolo",
                    "format": "pytorch",
                    "predicted_class": "No objects detected",
                    "confidence": 0.0,
                    "detections": [],
                    "processing_time_ms": round((time.time() - start_time) * 1000, 2)
                }
            else:
                detections = []
                for box in results[0].boxes:
                    detections.append({
                        "class": results[0].names[int(box.cls[0])],
                        "confidence": float(box.conf[0]),
                        "bbox": box.xyxy[0].tolist()
                    })
                
                best = max(detections, key=lambda x: x['confidence'])
                result = {
                    "success": True,
                    "model_used": model_name,
                    "model_type": "yolo",
                    "format": "pytorch",
                    "predicted_class": best['class'],
                    "confidence": round(best['confidence'] * 100, 2),
                    "detections": detections,
                    "total_objects": len(detections),
                    "processing_time_ms": round((time.time() - start_time) * 1000, 2)
                }
        
        else:
            processed_img = preprocess_image(image, model_info['input_size'])
            predictions = model_loader.predict(processed_img)
            
            predicted_idx = int(np.argmax(predictions))
            confidence = float(predictions[predicted_idx])
            
            class_indices = model_loader.class_indices
            if class_indices and len(predictions) == len(class_indices):
                predicted_class = class_indices.get(predicted_idx, f"Class_{predicted_idx}")
                all_predictions = {
                    class_indices.get(i, f"Class_{i}"): float(predictions[i])
                    for i in range(len(predictions))
                }
            else:
                logger.warning(f"Class indices mismatch for {model_name}: expected {len(class_indices) if class_indices else 'unknown'}, got {len(predictions)}")
                predicted_class = f"Class_{predicted_idx}"
                all_predictions = {f"Class_{i}": float(predictions[i]) for i in range(len(predictions))}
            
            result = {
                "success": True,
                "model_used": model_name,
                "model_type": "classification",
                "format": model_loader.format_used.value,
                "predicted_class": predicted_class,
                "confidence": round(confidence * 100, 2),
                "all_predictions": all_predictions,
                "processing_time_ms": round((time.time() - start_time) * 1000, 2),
                "from_cache": False
            }
        
        if use_cache:
            cache_key = get_cache_key(contents, model_name)
            prediction_cache[cache_key] = result.copy()
            if len(prediction_cache) > 100:
                prediction_cache.pop(next(iter(prediction_cache)))
        
        logger.info(f"✓ Prediction: {result['predicted_class']} ({result['confidence']}%) - {model_name}")
        return JSONResponse(result)
    
    except HTTPException:
        raise
    except ValueError as e:
        return JSONResponse({
            "success": False,
            "error": str(e),
            "model_used": model_name
        }, status_code=400)
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}", exc_info=True)
        return JSONResponse({
            "success": False,
            "error": str(e),
            "model_used": model_name
        }, status_code=500)


@app.get("/api/stats")
async def get_stats():
    return {
        "total_models": len(DISCOVERED_MODELS),
        "loaded_models": len(loaded_models),
        "cache_size": len(prediction_cache),
        "keras_version": "3" if IS_KERAS3 else "2",
        "models_detail": {
            name: {
                "description": info["description"],
                "formats": [fmt.value for fmt in info["working_formats"]],
                "loaded": name in loaded_models
            }
            for name, info in DISCOVERED_MODELS.items()
        }
    }


@app.delete("/api/cache")
async def clear_cache():
    size = len(prediction_cache)
    prediction_cache.clear()
    logger.info(f"Cleared {size} cached predictions")
    return {"success": True, "message": f"Cleared {size} cached predictions"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")