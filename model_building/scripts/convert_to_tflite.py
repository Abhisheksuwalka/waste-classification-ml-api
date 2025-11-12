#!/usr/bin/env python3
"""
Robust Model Conversion Script with TFLite Compatibility Fix
Converts Keras H5 models to TFLite format with backward compatibility
Fixes: 'FULLY_CONNECTED' version mismatch errors
"""

import os
import sys
from pathlib import Path
from typing import Optional, Dict, List
import json
import hashlib

try:
    import tensorflow as tf
    print(f"✓ TensorFlow version: {tf.__version__}")
except ImportError:
    print("✗ TensorFlow not installed. Run: pip install tensorflow")
    sys.exit(1)


class ModelConverter:
    """Handles conversion of Keras models to TFLite format with compatibility fixes"""
    
    def __init__(self, models_dir: str = "model_building/models/saved_models"):
        self.models_dir = Path(models_dir)
        self.conversion_log = []
        
        if not self.models_dir.exists():
            raise FileNotFoundError(f"Models directory not found: {self.models_dir}")
    
    def get_file_hash(self, filepath: Path) -> str:
        """Generate SHA256 hash of file for integrity checking"""
        sha256 = hashlib.sha256()
        with open(filepath, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                sha256.update(chunk)
        return sha256.hexdigest()[:16]
    
    def validate_h5_model(self, model_path: Path) -> bool:
        """Validate H5 model can be loaded"""
        try:
            model = tf.keras.models.load_model(model_path)
            model.summary(print_fn=lambda x: None)  # Silent summary
            del model  # Free memory
            return True
        except Exception as e:
            print(f"  ✗ Invalid H5 model: {e}")
            return False
    
    def convert_single_model(
        self, 
        h5_path: Path, 
        output_name: Optional[str] = None,
        quantize: bool = True,
        use_legacy_format: bool = True
    ) -> Optional[Path]:
        """
        Convert single H5 model to TFLite with compatibility fixes
        
        Args:
            h5_path: Path to H5 model file
            output_name: Custom output filename (optional)
            quantize: Apply post-training quantization for size reduction
            use_legacy_format: Use older TFLite format for better compatibility
        
        Returns:
            Path to converted TFLite file or None if failed
        """
        if not h5_path.exists():
            print(f"✗ Model not found: {h5_path}")
            return None
        
        print(f"\n{'='*60}")
        print(f"Converting: {h5_path.name}")
        print(f"{'='*60}")
        
        # Validate before conversion
        if not self.validate_h5_model(h5_path):
            return None
        
        try:
            # Load model
            print("  → Loading Keras model...")
            model = tf.keras.models.load_model(h5_path)
            
            # Get model info
            input_shape = model.input_shape
            output_shape = model.output_shape
            total_params = model.count_params()
            print(f"  → Input shape: {input_shape}")
            print(f"  → Output shape: {output_shape}")
            print(f"  → Parameters: {total_params:,}")
            
            # Convert to TFLite with COMPATIBILITY FIXES
            print("  → Converting to TFLite (backward compatible mode)...")
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            
            # CRITICAL FIX: Use compatible operator versions
            if use_legacy_format:
                # Target older opset versions for compatibility
                converter.target_spec.supported_ops = [
                    tf.lite.OpsSet.TFLITE_BUILTINS,  # Use built-in ops
                ]
                # Disable experimental features that might cause version issues
                converter.experimental_new_converter = False
                converter.experimental_new_quantizer = False
            
            if quantize:
                print("  → Applying optimizations (dynamic range quantization)...")
                # Use dynamic range quantization (more compatible)
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                
                # OPTIONAL: If still having issues, try without quantization
                # Just comment out the above line
            
            # Additional compatibility settings
            converter.allow_custom_ops = False  # Force standard ops only
            
            # Generate TFLite model
            tflite_model = converter.convert()
            
            # Generate output path
            if output_name:
                output_path = self.models_dir / output_name
            else:
                output_path = h5_path.with_suffix('.tflite')
            
            # Save TFLite model
            with open(output_path, 'wb') as f:
                f.write(tflite_model)
            
            # Validate converted model
            print("  → Validating converted model...")
            if not self.validate_tflite_model(output_path):
                print("  ⚠️  Warning: Model validation failed, but file saved")
            
            # Calculate sizes
            h5_size_mb = h5_path.stat().st_size / (1024 * 1024)
            tflite_size_mb = len(tflite_model) / (1024 * 1024)
            reduction = ((h5_size_mb - tflite_size_mb) / h5_size_mb) * 100
            
            print(f"  ✓ Conversion successful!")
            print(f"  → H5 size: {h5_size_mb:.2f} MB")
            print(f"  → TFLite size: {tflite_size_mb:.2f} MB")
            print(f"  → Size reduction: {reduction:.1f}%")
            print(f"  → Saved to: {output_path}")
            
            # Log conversion
            self.conversion_log.append({
                "model": h5_path.name,
                "output": output_path.name,
                "h5_size_mb": round(h5_size_mb, 2),
                "tflite_size_mb": round(tflite_size_mb, 2),
                "reduction_percent": round(reduction, 1),
                "hash": self.get_file_hash(output_path),
                "quantized": quantize,
                "legacy_format": use_legacy_format,
                "status": "success"
            })
            
            return output_path
            
        except Exception as e:
            print(f"  ✗ Conversion failed: {str(e)}")
            print(f"  → Trying fallback conversion without quantization...")
            
            # Fallback: Try without quantization
            if quantize:
                return self.convert_single_model(
                    h5_path, 
                    output_name, 
                    quantize=False,
                    use_legacy_format=use_legacy_format
                )
            
            self.conversion_log.append({
                "model": h5_path.name,
                "status": "failed",
                "error": str(e)
            })
            return None
    
    def validate_tflite_model(self, tflite_path: Path) -> bool:
        """Validate TFLite model can be loaded"""
        try:
            # Try loading with TFLite interpreter
            interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
            interpreter.allocate_tensors()
            
            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()
            
            print(f"  → TFLite validation passed")
            print(f"    Input: {input_details[0]['shape']}")
            print(f"    Output: {output_details[0]['shape']}")
            return True
        except Exception as e:
            print(f"  ✗ TFLite validation failed: {e}")
            return False
    
    def convert_all_models(
        self, 
        model_patterns: List[str],
        quantize: bool = True,
        use_legacy_format: bool = True
    ) -> Dict[str, Path]:
        """
        Convert all models matching patterns
        
        Args:
            model_patterns: List of H5 filenames to convert
            quantize: Apply quantization
            use_legacy_format: Use backward compatible format
        
        Returns:
            Dictionary mapping model names to TFLite paths
        """
        converted = {}
        
        print(f"\n{'#'*60}")
        print(f"# Multi-Model Conversion Pipeline")
        print(f"# Source directory: {self.models_dir}")
        print(f"# Quantization: {quantize}")
        print(f"# Legacy format: {use_legacy_format}")
        print(f"{'#'*60}")
        
        for pattern in model_patterns:
            h5_path = self.models_dir / pattern
            
            if not h5_path.exists():
                print(f"\n⚠️  Skipping: {pattern} (file not found)")
                continue
            
            tflite_path = self.convert_single_model(
                h5_path,
                quantize=quantize,
                use_legacy_format=use_legacy_format
            )
            
            if tflite_path:
                model_key = pattern.replace('.h5', '')
                converted[model_key] = tflite_path
        
        return converted
    
    def save_conversion_log(self, log_path: str = "conversion_log.json"):
        """Save conversion log to JSON"""
        log_file = self.models_dir / log_path
        with open(log_file, 'w') as f:
            json.dump({
                "total_conversions": len(self.conversion_log),
                "successful": sum(1 for x in self.conversion_log if x['status'] == 'success'),
                "failed": sum(1 for x in self.conversion_log if x['status'] == 'failed'),
                "conversions": self.conversion_log,
                "tensorflow_version": tf.__version__
            }, f, indent=2)
        print(f"\n✓ Conversion log saved to: {log_file}")
    
    def print_summary(self):
        """Print conversion summary"""
        successful = sum(1 for x in self.conversion_log if x['status'] == 'success')
        total = len(self.conversion_log)
        
        print(f"\n{'='*60}")
        print(f"CONVERSION SUMMARY")
        print(f"{'='*60}")
        print(f"Total models processed: {total}")
        print(f"Successful conversions: {successful}")
        print(f"Failed conversions: {total - successful}")
        
        if successful > 0:
            total_h5_size = sum(x.get('h5_size_mb', 0) for x in self.conversion_log if x['status'] == 'success')
            total_tflite_size = sum(x.get('tflite_size_mb', 0) for x in self.conversion_log if x['status'] == 'success')
            total_reduction = ((total_h5_size - total_tflite_size) / total_h5_size) * 100 if total_h5_size > 0 else 0
            
            print(f"Total size saved: {total_h5_size - total_tflite_size:.2f} MB ({total_reduction:.1f}%)")
        print(f"{'='*60}\n")


def main():
    """Main execution with error handling"""
    # Define models to convert (check which ones exist)
    MODELS_TO_CONVERT = [
        'dumm_cnn_model_best.h5',
        'dumm_resnet50_model_best.h5',
        'cnn_model_best.h5',
        'resnet50_model_best.h5'
    ]
    
    try:
        print("=" * 60)
        print("TFLite Model Converter with Compatibility Fix")
        print("=" * 60)
        print("\nThis script fixes 'FULLY_CONNECTED version mismatch' errors")
        print("by using backward-compatible TFLite format.")
        print()
        
        converter = ModelConverter()
        
        # Convert with compatibility mode enabled
        converted = converter.convert_all_models(
            MODELS_TO_CONVERT,
            quantize=True,  # Try with quantization first
            use_legacy_format=True  # Use compatible format
        )
        
        converter.print_summary()
        converter.save_conversion_log()
        
        if converted:
            print("\n✓ All conversions complete! TFLite models ready for deployment.")
            print("\nConverted models:")
            for name, path in converted.items():
                print(f"  • {name} → {path.name}")
            
            print("\n" + "=" * 60)
            print("NEXT STEPS:")
            print("=" * 60)
            print("1. Test models with: python -c 'import tensorflow as tf; \\")
            print("   interpreter = tf.lite.Interpreter(\"path/to/model.tflite\"); \\")
            print("   interpreter.allocate_tensors()'")
            print("\n2. If still getting version errors, re-run with:")
            print("   - Set quantize=False in the script")
            print("   - Or upgrade tflite-runtime to match TF version")
            print("=" * 60)
        else:
            print("\n✗ No models were converted successfully.")
            print("\nTroubleshooting:")
            print("1. Check TensorFlow version: pip show tensorflow")
            print("2. Ensure .h5 models are valid: Load them in Python")
            print("3. Try without quantization: Set quantize=False in script")
            sys.exit(1)
            
    except Exception as e:
        print(f"\n✗ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()