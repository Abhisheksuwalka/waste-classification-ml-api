import numpy as np

import json
from sklearn.utils.class_weight import compute_class_weight

import os # <-- Make sure os is imported
import tensorflow as tf
from pathlib import Path

# --- Your Path Definitions ---
RAW_DATA = Path("../data/raw/waste-pictures")
PROCESSED_DATA = Path("../data/processed")
# ... (other paths)

# --- ADD THIS NEW CLEANING BLOCK ---
def clean_image_directories(directories_to_clean):
    """
    Recursively finds and deletes non-image files from a list of directories.
    This prevents the 'Unknown image file format' error.
    """
    total_files = 0
    VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
    print("--- Starting Directory Cleaning ---")
    
    deleted_count = 0
    for directory in directories_to_clean:
        if not directory.exists():
            print(f"Warning: Directory not found, skipping: {directory}")
            continue
            
        print(f"Scanning: {directory}...")
        for filepath in directory.rglob('*'):  # rglob scans recursively
            if filepath.is_file():
                # Check file extension (case-insensitive)
                total_files = total_files+1
                if filepath.suffix.lower() not in VALID_EXTENSIONS:
                    print(f"  Deleting non-image file: {filepath}")
                    try:
                        os.remove(filepath)
                        deleted_count += 1
                    except OSError as e:
                        print(f"  Error deleting {filepath}: {e}")

    print(f"total file - {total_files}")
                        
    if deleted_count > 0:
        print(f"--- Cleaning Complete: Deleted {deleted_count} invalid files. ---")
    else:
        print(f"--- Cleaning Complete: No invalid files found. ---")

# List of all parent directories to clean
# We clean the main 'train' and 'val' folders
directories_to_clean = [
    PROCESSED_DATA / "train",
    PROCESSED_DATA / "val",
    PROCESSED_DATA / "test"
]

# Run the cleaning function *before* loading data
clean_image_directories(directories_to_clean)

# --- END OF NEW BLOCK ---


# ... (rest of your script starts here)
# Hyperparameters: Tuned for waste CV...
IMG_SIZE = (224, 224)
# ...


# --- Starting Directory Cleaning ---
# Scanning: ../data/processed/train...
# Scanning: ../data/processed/val...
# Scanning: ../data/processed/test...
# total file - 92628
# --- Cleaning Complete: No invalid files found. ---


import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger, TensorBoard
from sklearn.utils.class_weight import compute_class_weight  # For imbalance handling
from pathlib import Path
import json
import matplotlib.pyplot as plt
import os



# Reproducibility: Set seeds to ensure same init/weights across runs (critical for debugging baselines)
tf.random.set_seed(42)
np.random.seed(42)

import glob
import os
# Paths: Separate raw (untouched val) from processed (augmented train only)
RAW_DATA = Path("../data/raw/waste-pictures")  # Val from here (no aug to avoid leakage)
PROCESSED_DATA = Path("../data/processed")     # Train from here (offline aug already done)
MODELS_DIR = Path("../models/saved_models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR = MODELS_DIR / "logs"                # Dedicated logs for TensorBoard
LOGS_DIR.mkdir(exist_ok=True)


import glob
import os

# --- ADD THIS NEW CACHE-CLEANING BLOCK ---
print("--- Clearing Old Cache Files ---")

# Define the cache file prefixes
train_cache_prefix = PROCESSED_DATA / "_train_cache"
val_cache_prefix = RAW_DATA / "_val_cache"

# Use glob to find all files starting with these prefixes (data, index, and lockfiles)
files_to_delete = glob.glob(f"{train_cache_prefix}*")
files_to_delete.extend(glob.glob(f"{val_cache_prefix}*"))

if not files_to_delete:
    print("No old cache files found. Proceeding.")
else:
    print("Found and deleting the following old cache files:")
    deleted_count = 0
    for f in files_to_delete:
        try:
            os.remove(f)
            print(f"  Deleted: {f}")
            deleted_count += 1
        except OSError as e:
            # This can happen if the file is genuinely in use (e.g., another script)
            print(f"  Error deleting {f}: {e}. Skipping.")
    print(f"--- Cache Cleared: {deleted_count} files removed ---")


# Hyperparameters: Tuned for waste CV (varied lighting/textures); 224x224 std for efficiency
IMG_SIZE = (224, 224)
BATCH_SIZE = 32  # GPU-friendly; adjust down if OOM (e.g., 16 for Colab)
EPOCHS = 2      # Higher ceiling; early stopping handles early convergence
INITIAL_LR = 0.001  # Starts aggressive; scheduler reduces if plateau


# Detect GPU for speedup (logs if available; falls back to CPU gracefully)
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)  # Dynamic alloc to avoid OOM
        print(f"Using {len(gpus)} GPU(s) for training.")
    except RuntimeError as e:
        print(f"GPU setup error: {e}")
else:
    print("No GPU found; training on CPU (slower).")
    
    
    
import tensorflow as tf
from pathlib import Path

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.042),  # Approx 15 degrees
    layers.RandomTranslation(height_factor=0.1, width_factor=0.1),
    layers.RandomZoom(0.1),
], name="data_augmentation")

# 1. Define Image Preprocessing and Augmentation (Optional but recommended)
def preprocess(image, label):
    """Rescales images to [0, 1] for model input."""
    # Convert image to float32 and scale
    image = tf.image.convert_image_dtype(image, dtype=tf.float32)
    return image, label

# Data Augmentation: Light online on top of offline (prevents over-aug artifacts like excessive blur)
# Why these params? Rotation/shift/zoom mimic real bin angles/distances; flip for symmetry; lower ranges post-offline

# Load Data: Use processed/train (aug'd), raw/val (pristine)
# Why flow_from_directory? Auto-labels subdirs as classes; shuffles for SGD

print("Loading Training Dataset...")
train_ds = tf.keras.utils.image_dataset_from_directory(
    PROCESSED_DATA / "train",
    labels='inferred',
    label_mode='categorical',
    image_size=IMG_SIZE,
    interpolation='bilinear',
    batch_size=BATCH_SIZE,
    seed=42,
    shuffle=True,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    RAW_DATA / "val",
    labels='inferred',
    label_mode='categorical',
    image_size=IMG_SIZE,
    interpolation='bilinear',
    batch_size=BATCH_SIZE,
    seed=42,
    shuffle=False,
)

# # 4. Apply Preprocessing and Optimization (Performance)
# train_ds = train_ds.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE).cache().prefetch(tf.data.AUTOTUNE)
# val_ds = val_ds.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE).cache().prefetch(tf.data.AUTOTUNE)

# AFTER (Caches to disk, fixes OOM)
print("Mapping and Caching Training Dataset to disk...")
train_ds = train_ds.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE).cache(str(PROCESSED_DATA / "_train_cache"))

print("Mapping and Caching Validation Dataset to disk...")
val_ds = val_ds.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE).cache(str(RAW_DATA / "_val_cache"))

train_ds = train_ds.map(
    lambda x, y: (data_augmentation(x, training=True), y), 
    num_parallel_calls=tf.data.AUTOTUNE
)

# Add prefetch to both datasets for performance
train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(tf.data.AUTOTUNE)


# Loading Training Dataset...
# Found 86405 files belonging to 34 classes.
# Found 4650 files belonging to 34 classes.
# Mapping and Caching Training Dataset to disk...
# Mapping and Caching Validation Dataset to disk...


import numpy as np
import json
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers

# --- 1. Load Raw Datasets ---
# We add '_raw' to the names to be clear
print("Loading Raw Training Dataset...")

train_ds_raw = tf.keras.utils.image_dataset_from_directory(
    PROCESSED_DATA / "train",
    labels='inferred',
    label_mode='categorical',
    image_size=IMG_SIZE,
    interpolation='bilinear',
    batch_size=BATCH_SIZE,
    seed=42,
    shuffle=True,
)

print("Loading Raw Validation Dataset...")
val_ds_raw = tf.keras.utils.image_dataset_from_directory(
    RAW_DATA / "val",
    labels='inferred',
    label_mode='categorical',
    image_size=IMG_SIZE,
    interpolation='bilinear',
    batch_size=BATCH_SIZE,
    seed=42,
    shuffle=False,
)

# --- 2. Extract Metadata (FIXES THE ERROR) ---
# We do this NOW, before any .map(), .cache(), or .prefetch()
print("Extracting metadata...")

# Dynamically set NUM_CLASSES: Infer from train_ds_raw
NUM_CLASSES = len(train_ds_raw.class_names)
print(f"Detected {NUM_CLASSES} classes.")

# Verify class consistency (using val_ds_raw)
if set(train_ds_raw.class_names) != set(val_ds_raw.class_names):
    raise ValueError("Train/val class mismatch! Check folder structures.")

# Save class indices: Maps class names to indices (for inference mapping)
class_indices = {name: i for i, name in enumerate(train_ds_raw.class_names)}
with open(MODELS_DIR / "class_indices.json", 'w') as f:
    json.dump(class_indices, f, indent=2)

print(f"Classes: {class_indices}")

# Compute class weights: Extract all labels from train_ds_raw
# This iterates through the dataset once to get labels.
print("Calculating class weights...")
all_labels_one_hot = np.concatenate([y for x, y in train_ds_raw], axis=0)
y_train_indices = np.argmax(all_labels_one_hot, axis=1)

class_weights = compute_class_weight(
    'balanced',
    classes=np.unique(y_train_indices),
    y=y_train_indices
)
class_weight_dict = {i: class_weights[i] for i in range(NUM_CLASSES)}
print("Class weights computed for imbalance handling.")

# --- 3. Define Augmentation & Final Pipelines ---
# (This replaces your old train_datagen)
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.042),  # Approx 15 degrees
    layers.RandomTranslation(height_factor=0.1, width_factor=0.1),
    layers.RandomZoom(0.1),
], name="data_augmentation")

# Now, we build the final, efficient data pipelines
print("Mapping and Caching Training Dataset to disk...")
train_ds = train_ds_raw.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
train_ds = train_ds.cache(str(PROCESSED_DATA / "_train_cache")) # Cache to disk
train_ds = train_ds.map(
    lambda x, y: (data_augmentation(x, training=True), y),
    num_parallel_calls=tf.data.AUTOTUNE
)
train_ds = train_ds.prefetch(tf.data.AUTOTUNE)

print("Mapping and Caching Validation Dataset to disk...")
val_ds = val_ds_raw.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
val_ds = val_ds.cache(str(RAW_DATA / "_val_cache")) # Cache to disk
val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

print("Data pipelines built successfully.")

# Loading Raw Training Dataset...
# Found 86405 files belonging to 34 classes.
# Loading Raw Validation Dataset...
# Found 4650 files belonging to 34 classes.
# Extracting metadata...
# Detected 34 classes.
# Classes: {'XLight': 0, 'bandaid': 1, 'battery': 2, 'bowlsanddishes': 3, 'bread': 4, 'bulb': 5, 'cans': 6, 'carton': 7, 'chopsticks': 8, 'cigarettebutt': 9, 'diapers': 10, 'facialmask': 11, 'glassbottle': 12, 'leaflet': 13, 'leftovers': 14, 'medicinebottle': 15, 'milkbox': 16, 'nailpolishbottle': 17, 'napkin': 18, 'newspaper': 19, 'nut': 20, 'penholder': 21, 'pesticidebottle': 22, 'plasticbag': 23, 'plasticbottle': 24, 'plasticene': 25, 'rag': 26, 'tabletcapsule': 27, 'thermometer': 28, 'toothbrush': 29, 'toothpastetube': 30, 'toothpick': 31, 'traditionalChinesemedicine': 32, 'watermelonrind': 33}
# Calculating class weights...
# 2025-11-12 04:34:13.047818: W tensorflow/core/lib/png/png_io.cc:95] PNG warning: iCCP: known incorrect sRGB profile
# 2025-11-12 04:34:18.894952: W tensorflow/core/lib/png/png_io.cc:95] PNG warning: iCCP: known incorrect sRGB profile
# 2025-11-12 04:34:30.309622: I tensorflow/core/framework/local_rendezvous.cc:407] Local rendezvous is aborting with status: OUT_OF_RANGE: End of sequence
# Class weights computed for imbalance handling.
# Mapping and Caching Training Dataset to disk...
# Mapping and Caching Validation Dataset to disk...
# Data pipelines built successfully.



def build_cnn_model(num_classes: int):
    """Build deeper custom CNN: VGG-like blocks for feature hierarchy (edges → shapes → semantics).
    Why this arch? 5 conv blocks capture waste details (labels/textures); ~4M params (lightweight).
    BN after conv: Normalizes activations (speeds convergence, reduces internal covariate shift).
    GlobalAvgPool: Spatial invariance, fewer params than Flatten (reduces overfitting 20-30%).
    L2 reg: Penalizes large weights (fights memorization on aug'd data).
    Dropout: Randomly drops units (0.25 conv, 0.5 dense: progressive to retain low-level feats).
    """
    model = keras.Sequential(name='WasteCNN')
    
    # Input: Explicit for clarity
    model.add(layers.Input(shape=(*IMG_SIZE, 3)))
    
    # Block 1: Low-level edges (32 filters, 3x3 kernel std for locality)
    model.add(layers.Conv2D(32, (3, 3), activation='relu', kernel_regularizer=keras.regularizers.l2(0.001)))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))  # Downsample: Reduces compute, adds translation invar
    model.add(layers.Dropout(0.25))
    
    # Block 2: Textures (double filters for hierarchy)
    model.add(layers.Conv2D(64, (3, 3), activation='relu', kernel_regularizer=keras.regularizers.l2(0.001)))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))
    
    # Block 3: Mid-level shapes
    model.add(layers.Conv2D(128, (3, 3), activation='relu', kernel_regularizer=keras.regularizers.l2(0.001)))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))
    
    # Block 4: Higher semantics (deeper for 34 classes)
    model.add(layers.Conv2D(256, (3, 3), activation='relu', kernel_regularizer=keras.regularizers.l2(0.001)))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))
    
    # Block 5: Fine details (e.g., bottle labels)
    model.add(layers.Conv2D(512, (3, 3), activation='relu', kernel_regularizer=keras.regularizers.l2(0.001)))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))
    
    # Classifier: GlobalAvgPool preserves spatial info better than Flatten; Dense with BN/Dropout
    model.add(layers.GlobalAveragePooling2D())  # Avg over spatial dims: Robust to loc shifts
    model.add(layers.Dense(512, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001)))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(0.5))  # Higher dropout here: Dense layers overfit easier
    model.add(layers.Dense(num_classes, activation='softmax'))  # Output: Prob dist over classes
    
    return model





# Create/compile: AdamW (Adam + weight decay: Better reg than plain Adam for convs)
model = build_cnn_model(NUM_CLASSES)
model.compile(
    optimizer=keras.optimizers.AdamW(learning_rate=INITIAL_LR, weight_decay=0.0001),  # WD: Implicit L2 for stability
    loss='categorical_crossentropy',  # Multi-class log-loss: Penalizes confident wrongs
    metrics=['accuracy']              # Top-1 acc; add 'top_k_categorical_accuracy' if needed
)

print(model.summary())  # Params overview: Expect ~4-5M trainable




# Callbacks: Comprehensive for prod monitoring
callbacks = [
    # Best model: Save on val_acc peak (mode='max' for acc)
    ModelCheckpoint(
        MODELS_DIR / 'cnn_model_best.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1,
        mode='max'
    ),
    # Early stop: Patience=7 (deeper model); restore best to avoid degradation
    EarlyStopping(
        monitor='val_loss',
        patience=7,
        restore_best_weights=True,
        verbose=1
    ),
    # LR scheduler: Halve LR if val_loss plateaus (adapts to convergence phase)
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1
    ),
    # Log metrics to CSV: Easy post-analysis (e.g., pandas viz)
    CSVLogger(LOGS_DIR / 'training_log.csv', append=True),
    # TensorBoard: Viz curves/grads in browser (run: tensorboard --logdir=../models/saved_models/logs)
    TensorBoard(log_dir=LOGS_DIR, histogram_freq=1, write_graph=True)
]



# Train: Use weights/steps for balanced, full-dataset epochs
history = model.fit(
    train_ds,
    # steps_per_epoch=steps_per_epoch,
    epochs=EPOCHS,
    validation_data=val_ds,
    # validation_steps=validation_steps,
    class_weight=class_weight_dict,  # Apply imbalance fix
    callbacks=callbacks,
    verbose=1
)



# 2699/2701 ━━━━━━━━━━━━━━━━━━━━ 0s 89ms/step - accuracy: 0.1144 - loss: 4.5539
# 2025-11-12 04:39:06.437689: I external/local_xla/xla/service/gpu/autotuning/conv_algorithm_picker.cc:546] Omitted potentially buggy algorithm eng14{k25=0} for conv (f32[5,32,222,222]{3,2,1,0}, u8[0]{0}) custom-call(f32[5,3,224,224]{3,2,1,0}, f32[32,3,3,3]{3,2,1,0}, f32[32]{0}), window={size=3x3}, dim_labels=bf01_oi01->bf01, custom_call_target="__cudnn$convBiasActivationForward", backend_config={"operation_queue_id":"0","wait_on_operation_queues":[],"cudnn_conv_backend_config":{"activation_mode":"kNone","conv_result_scale":1,"side_input_scale":0,"leakyrelu_alpha":0},"force_earliest_schedule":false,"reification_cost":[]}
# 2025-11-12 04:39:06.770020: E external/local_xla/xla/stream_executor/cuda/cuda_timer.cc:86] Delay kernel timed out: measured time has sub-optimal accuracy. There may be a missing warmup execution, please investigate in Nsight Systems.
# 2025-11-12 04:39:06.999056: E external/local_xla/xla/stream_executor/cuda/cuda_timer.cc:86] Delay kernel timed out: measured time has sub-optimal accuracy. There may be a missing warmup execution, please investigate in Nsight Systems.
# 2025-11-12 04:39:07.066511: I external/local_xla/xla/service/gpu/autotuning/conv_algorithm_picker.cc:546] Omitted potentially buggy algorithm eng14{k25=0} for conv (f32[5,64,109,109]{3,2,1,0}, u8[0]{0}) custom-call(f32[5,32,111,111]{3,2,1,0}, f32[64,32,3,3]{3,2,1,0}, f32[64]{0}), window={size=3x3}, dim_labels=bf01_oi01->bf01, custom_call_target="__cudnn$convBiasActivationForward", backend_config={"operation_queue_id":"0","wait_on_operation_queues":[],"cudnn_conv_backend_config":{"activation_mode":"kNone","conv_result_scale":1,"side_input_scale":0,"leakyrelu_alpha":0},"force_earliest_schedule":false,"reification_cost":[]}
# 2025-11-12 04:39:07.214807: E external/local_xla/xla/stream_executor/cuda/cuda_timer.cc:86] Delay kernel timed out: measured time has sub-optimal accuracy. There may be a missing warmup execution, please investigate in Nsight Systems.
# 2025-11-12 04:39:07.354060: E external/local_xla/xla/stream_executor/cuda/cuda_timer.cc:86] Delay kernel timed out: measured time has sub-optimal accuracy. There may be a missing warmup execution, please investigate in Nsight Systems.
# 2025-11-12 04:39:07.413118: I external/local_xla/xla/service/gpu/autotuning/conv_algorithm_picker.cc:546] Omitted potentially buggy algorithm eng14{k25=0} for conv (f32[5,128,52,52]{3,2,1,0}, u8[0]{0}) custom-call(f32[5,64,54,54]{3,2,1,0}, f32[128,64,3,3]{3,2,1,0}, f32[128]{0}), window={size=3x3}, dim_labels=bf01_oi01->bf01, custom_call_target="__cudnn$convBiasActivationForward", backend_config={"operation_queue_id":"0","wait_on_operation_queues":[],"cudnn_conv_backend_config":{"activation_mode":"kNone","conv_result_scale":1,"side_input_scale":0,"leakyrelu_alpha":0},"force_earliest_schedule":false,"reification_cost":[]}
# 2025-11-12 04:39:07.507196: I external/local_xla/xla/service/gpu/autotuning/conv_algorithm_picker.cc:546] Omitted potentially buggy algorithm eng14{k25=0} for conv (f32[5,256,24,24]{3,2,1,0}, u8[0]{0}) custom-call(f32[5,128,26,26]{3,2,1,0}, f32[256,128,3,3]{3,2,1,0}, f32[256]{0}), window={size=3x3}, dim_labels=bf01_oi01->bf01, custom_call_target="__cudnn$convBiasActivationForward", backend_config={"operation_queue_id":"0","wait_on_operation_queues":[],"cudnn_conv_backend_config":{"activation_mode":"kNone","conv_result_scale":1,"side_input_scale":0,"leakyrelu_alpha":0},"force_earliest_schedule":false,"reification_cost":[]}
# 2025-11-12 04:39:07.542090: I external/local_xla/xla/service/gpu/autotuning/conv_algorithm_picker.cc:546] Omitted potentially buggy algorithm eng14{k25=0} for conv (f32[5,512,10,10]{3,2,1,0}, u8[0]{0}) custom-call(f32[5,256,12,12]{3,2,1,0}, f32[512,256,3,3]{3,2,1,0}, f32[512]{0}), window={size=3x3}, dim_labels=bf01_oi01->bf01, custom_call_target="__cudnn$convBiasActivationForward", backend_config={"operation_queue_id":"0","wait_on_operation_queues":[],"cudnn_conv_backend_config":{"activation_mode":"kNone","conv_result_scale":1,"side_input_scale":0,"leakyrelu_alpha":0},"force_earliest_schedule":false,"reification_cost":[]}
# 2701/2701 ━━━━━━━━━━━━━━━━━━━━ 0s 92ms/step - accuracy: 0.1145 - loss: 4.5534
# 2025-11-12 04:39:13.117797: I tensorflow/core/framework/local_rendezvous.cc:407] Local rendezvous is aborting with status: INVALID_ARGUMENT: Unknown image file format. One of JPEG, PNG, GIF, BMP, WebP required.
# 	 [[{{node decode_image/DecodeImage}}]]
# 	 [[IteratorGetNext]]
# 2025-11-12 04:39:13.117835: I tensorflow/core/framework/local_rendezvous.cc:426] Local rendezvous recv item cancelled. Key hash: 16812647274653286047
# 2025-11-12 04:39:13.117858: I tensorflow/core/framework/local_rendezvous.cc:426] Local rendezvous recv item cancelled. Key hash: 12663569228376840672
# ---------------------------------------------------------------------------
# InvalidArgumentError                      Traceback (most recent call last)
# Cell In[13], line 2
#       1 # Train: Use weights/steps for balanced, full-dataset epochs
# ----> 2 history = model.fit(
#       3     train_ds,
#       4     # steps_per_epoch=steps_per_epoch,
#       5     epochs=EPOCHS,
#       6     validation_data=val_ds,
#       7     # validation_steps=validation_steps,
#       8     class_weight=class_weight_dict,  # Apply imbalance fix
#       9     callbacks=callbacks,
#      10     verbose=1
#      11 )

# File ~/waste_env/lib/python3.12/site-packages/keras/src/utils/traceback_utils.py:122, in filter_traceback.<locals>.error_handler(*args, **kwargs)
#     119     filtered_tb = _process_traceback_frames(e.__traceback__)
#     120     # To get the full stack trace, call:
#     121     # `keras.config.disable_traceback_filtering()`
# --> 122     raise e.with_traceback(filtered_tb) from None
#     123 finally:
#     124     del filtered_tb

# File ~/waste_env/lib/python3.12/site-packages/tensorflow/python/eager/execute.py:53, in quick_execute(op_name, num_outputs, inputs, attrs, ctx, name)
#      51 try:
#      52   ctx.ensure_initialized()
# ---> 53   tensors = pywrap_tfe.TFE_Py_Execute(ctx._handle, device_name, op_name,
#      54                                       inputs, attrs, num_outputs)
#      55 except core._NotOkStatusException as e:
#      56   if name is not None:

# InvalidArgumentError: Graph execution error:

# Detected at node decode_image/DecodeImage defined at (most recent call last):
# <stack traces unavailable>
# Detected at node decode_image/DecodeImage defined at (most recent call last):
# <stack traces unavailable>
# 2 root error(s) found.
#   (0) INVALID_ARGUMENT:  Unknown image file format. One of JPEG, PNG, GIF, BMP, WebP required.
# 	 [[{{node decode_image/DecodeImage}}]]
# 	 [[IteratorGetNext]]
# 	 [[IteratorGetNext/_4]]
#   (1) INVALID_ARGUMENT:  Unknown image file format. One of JPEG, PNG, GIF, BMP, WebP required.
# 	 [[{{node decode_image/DecodeImage}}]]
# 	 [[IteratorGetNext]]
# 0 successful operations.
# 0 derived errors ignored. [Op:__inference_multi_step_on_iterator_40563]