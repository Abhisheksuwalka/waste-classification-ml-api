"""
Fix H5 models saved with newer TensorFlow to work with TF 2.15
Run this script to convert problematic models
"""

import tensorflow as tf
from pathlib import Path
import json

print(f"TensorFlow version: {tf.__version__}")

MODELS_DIR = Path("model_building/models/saved_models")

def fix_h5_model(model_path: Path, output_path: Path = None):
    """
    Load and re-save H5 model to fix compatibility issues
    """
    if output_path is None:
        output_path = model_path.parent / f"{model_path.stem}_fixed.h5"
    
    print(f"\nProcessing: {model_path.name}")
    
    try:
        # Try loading with compile=False
        print("  Attempting to load model...")
        
        # Load the saved model format instead if H5 fails
        savedmodel_path = model_path.parent / f"{model_path.stem.replace('_model_best', '').replace('_model_final', '')}_savedmodel"
        
        if savedmodel_path.exists():
            print(f"  Found SavedModel alternative: {savedmodel_path}")
            model = tf.keras.models.load_model(savedmodel_path, compile=False)
        else:
            # Try to load H5 with custom objects
            model = tf.keras.models.load_model(
                model_path, 
                compile=False,
                custom_objects={'InputLayer': tf.keras.layers.InputLayer}
            )
        
        print(f"  ✓ Model loaded successfully")
        print(f"  Input shape: {model.input_shape}")
        print(f"  Output shape: {model.output_shape}")
        
        # Re-save in compatible format
        print(f"  Saving to: {output_path}")
        model.save(output_path, save_format='h5')
        print(f"  ✓ Saved successfully")
        
        # Verify the fixed model loads
        test_model = tf.keras.models.load_model(output_path, compile=False)
        del test_model
        print(f"  ✓ Verified - fixed model loads correctly")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return False


def convert_savedmodel_to_h5(savedmodel_path: Path, output_h5: Path):
    """
    Convert SavedModel to H5 format
    """
    print(f"\nConverting SavedModel to H5: {savedmodel_path.name}")
    
    try:
        model = tf.keras.models.load_model(savedmodel_path, compile=False)
        print(f"  ✓ Loaded SavedModel")
        
        model.save(output_h5, save_format='h5')
        print(f"  ✓ Saved as: {output_h5.name}")
        
        return True
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return False

def main():
    """Fix all problematic H5 models"""
    
    print("="*60)
    print("H5 Model Compatibility Fixer")
    print("="*60)
    
    # Models that need fixing based on your logs
    problematic_models = [
        "cnn_model_best.h5",
        "resnet50_model_best.h5",
        "dumm_cnn_model_best.h5",
        "dumm_resnet50_model_best.h5",
    ]
    
    fixed_count = 0
    
    for model_name in problematic_models:
        model_path = MODELS_DIR / model_name
        
        if not model_path.exists():
            print(f"\n✗ Not found: {model_name}")
            continue
        
        # Try to fix using SavedModel
        base_name = model_name.replace("_model_best.h5", "").replace("_model_final.h5", "")
        savedmodel_path = MODELS_DIR / f"{base_name}_savedmodel"
        
        if savedmodel_path.exists():
            print(f"\n{'='*60}")
            print(f"Using SavedModel to fix: {model_name}")
            print(f"{'='*60}")
            
            output_path = MODELS_DIR / f"{model_path.stem}_fixed.h5"
            
            if convert_savedmodel_to_h5(savedmodel_path, output_path):
                fixed_count += 1
                print(f"\n✓ Successfully fixed: {model_name}")
                print(f"  Original: {model_name}")
                print(f"  Fixed: {output_path.name}")
                print(f"\nTo use the fixed model, either:")
                print(f"  1. Rename: mv {output_path.name} {model_name}")
                print(f"  2. Or update your code to use: {output_path.name}")
        else:
            print(f"\n✗ Cannot fix {model_name}: No SavedModel alternative found")
    
    print(f"\n{'='*60}")
    print(f"Summary: Fixed {fixed_count}/{len(problematic_models)} models")
    print(f"{'='*60}")
    
    if fixed_count > 0:
        print("\nNext steps:")
        print("1. Test the fixed models with the API")
        print("2. If they work, replace the originals:")
        for model_name in problematic_models:
            base = model_name.replace(".h5", "")
            print(f"   mv {MODELS_DIR}/{base}_fixed.h5 {MODELS_DIR}/{model_name}")


if __name__ == "__main__":
    main()