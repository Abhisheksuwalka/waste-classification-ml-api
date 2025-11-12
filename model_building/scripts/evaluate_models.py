import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import json

# Paths
PROCESSED_DATA = Path("../data/processed")
MODELS_DIR = Path("../models/saved_models")
VIZ_PATH = Path("../visualizations")

# check if these folders exist print true or false
print("Processed Data Path Exists:", PROCESSED_DATA.exists())
print("Models Directory Exists:", MODELS_DIR.exists())
print("Visualizations Path Exists:", VIZ_PATH.exists())

# Load test data
test_datagen = ImageDataGenerator(rescale=1./255)
test_generator = test_datagen.flow_from_directory(
    PROCESSED_DATA / "test",
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

# Load class names
with open(MODELS_DIR / "class_indices.json", 'r') as f:
    class_indices = json.load(f)
    class_names = list(class_indices.keys())

# Evaluate Model Function
def evaluate_model(model_path, model_name):
    print(f"\n=== EVALUATING {model_name} ===")
    
    # Load model
    model = keras.models.load_model(model_path)
    
    # Predict
    predictions = model.predict(test_generator)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_generator.classes
    
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    
    # Classification Report
    report = classification_report(y_true, y_pred, target_names=class_names)
    print(report)
    
    # Save report
    with open(VIZ_PATH / f"{model_name}_report.txt", 'w') as f:
        f.write(f"Model: {model_name}\n")
        f.write(f"Accuracy: {accuracy:.4f}\n\n")
        f.write(report)
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix - {model_name}', fontsize=16)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(VIZ_PATH / f"{model_name}_confusion_matrix.png", dpi=300)
    plt.close()
    
    return accuracy

# Evaluate all models
accuracies = {}


if (MODELS_DIR / 'dumm_cnn_model_best.h5').exists():
    accuracies['dummy-CNN'] = evaluate_model(MODELS_DIR / 'dumm_cnn_model_best.h5', 'CNN')

if (MODELS_DIR / 'cnn_model_best.h5').exists():
    accuracies['CNN'] = evaluate_model(MODELS_DIR / 'cnn_model_best.h5', 'CNN')


if (MODELS_DIR / 'dumm_resnet50_model_best.h5').exists():
    accuracies['dumm_ResNet50'] = evaluate_model(MODELS_DIR / 'dumm_resnet50_model_best.h5', 'ResNet50')

if (MODELS_DIR / 'resnet50_model_best.h5').exists():
    accuracies['ResNet50'] = evaluate_model(MODELS_DIR / 'resnet50_model_best.h5', 'ResNet50')

# Model Comparison Chart
if accuracies:
    models = list(accuracies.keys())
    scores = list(accuracies.values())
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, scores, color=['skyblue', 'salmon', 'lightgreen'][:len(models)])
    plt.title('Model Accuracy Comparison', fontsize=16, fontweight='bold')
    plt.ylabel('Accuracy', fontsize=12)
    plt.ylim([0, 1.0])
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(VIZ_PATH / 'model_comparison.png', dpi=300)
    plt.close()
    
    print("\n=== MODEL COMPARISON ===")
    for model, acc in accuracies.items():
        print(f"{model}: {acc:.4f}")
    
    # Save comparison
    with open(VIZ_PATH / 'model_comparison.txt', 'w') as f:
        for model, acc in accuracies.items():
            f.write(f"{model}: {acc:.4f}\n")

print("\n=== EVALUATION COMPLETE ===")