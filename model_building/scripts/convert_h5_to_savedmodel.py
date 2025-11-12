#!/usr/bin/env python3
"""Convert H5 to SavedModel format (more compatible)"""

import tensorflow as tf
from pathlib import Path

MODELS_DIR = Path("model_building/models/saved_models")

models = {
    "dumm_cnn_model_best.h5": "dumm_cnn_savedmodel",
    "dumm_resnet50_model_best.h5": "dumm_resnet50_savedmodel"
}

for h5_file, savedmodel_dir in models.items():
    h5_path = MODELS_DIR / h5_file
    
    if not h5_path.exists():
        print(f"⚠️  {h5_file} not found")
        continue
    
    print(f"Converting: {h5_file}")
    
    try:
        model = tf.keras.models.load_model(h5_path, compile=False)
        
        savedmodel_path = MODELS_DIR / savedmodel_dir
        tf.saved_model.save(model, str(savedmodel_path))
        
        print(f"✓ Saved to: {savedmodel_path}")
        
    except Exception as e:
        print(f"✗ Failed: {e}")