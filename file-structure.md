UP TO 4 LEVELS
```
.
├── Dockerfile
├── README.md
├── backend
│   ├── __init__.py
│   └── app
│       ├── __init__.py
│       ├── main.py
│       ├── models
│       │   └── __init__.py
│       ├── routes
│       │   └── __init__.py
│       ├── static
│       └── utils
│           └── __init__.py
├── file-structure.md
├── frontend
│   ├── static
│   │   ├── css
│   │   │   └── style.css
│   │   ├── favicon.ico
│   │   ├── images
│   │   ├── js
│   │   │   └── main.js
│   │   ├── manifest.json
│   │   └── sw.js
│   └── templates
│       ├── about.html
│       └── index.html
├── images
│   ├── 01_class_distribution.png
│   ├── 02_image_dimensions.png
│   ├── 03_sample_images_grid.png
│   ├── 04_color_distribution.png
│   ├── API-DOCS-PAGE-SCREENSHOT.png
│   ├── front-end-photo-upload-page.png
│   └── front-end-prediction-result-page.png
├── libraries.txt
├── logs
├── main.py
├── model_building
│   ├── __init__.py
│   ├── data
│   │   ├── processed
│   │   │   ├── test
│   │   │   ├── train
│   │   │   └── val
│   │   └── raw
│   │       ├── dataset_info.txt
│   │       └── waste-pictures
│   ├── models
│   │   └── saved_models
│   │       ├── class_indices.json
│   │       ├── cnn_history.npy
│   │       ├── cnn_model_best.h5
│   │       ├── cnn_model_final.h5
│   │       ├── cnn_model_final.keras
│   │       ├── conversion_log.json
│   │       ├── logs
│   │       ├── resnet50_model_best.h5
│   │       ├── resnet_class_indices.json
│   │       ├── resnet_logs
│   │       ├── training_history.png
│   │       ├── yolo_class_indices.json
│   │       ├── yolo_confmat.png
│   │       ├── yolo_custom_history.png
│   │       ├── yolo_history.png
│   │       ├── yolov8_best.pt
│   │       └── yolov8_final.pt
│   ├── notebooks
│   │   ├── Untitled.ipynb
│   │   ├── clean_processed_data_folder.ipynb
│   │   ├── cnn_model_final.keras
│   │   ├── create_dummy_model.ipynb
│   │   ├── data_analysis.ipynb
│   │   ├── data_augmentation.ipynb
│   │   ├── prepare_data.ipynb
│   │   ├── runs
│   │   │   └── classify
│   │   ├── train_cnn_h5.ipynb
│   │   ├── train_resnet50.ipynb
│   │   ├── train_yolov8.ipynb
│   │   ├── yolo11n.pt
│   │   └── yolov8n-cls.pt
│   ├── saved_models
│   │   ├── cnn_model_best.h5
│   │   ├── resnet50_model_best.h5
│   │   └── yolov8_best.pt
│   ├── scripts
│   │   ├── __init__.py
│   │   ├── convert_h5_to_savedmodel.py
│   │   ├── convert_to_tflite.py
│   │   ├── evaluate_models.py
│   │   ├── load_and_resave.py
│   │   ├── prepare_data.py
│   │   └── train_cnn_h5.py
│   └── visualizations
│       ├── 01_class_distribution.png
│       ├── 02_image_dimensions.png
│       ├── 03_sample_images_grid.png
│       ├── 04_color_distribution.png
│       ├── CNN_report.txt
│       ├── class_distribution.csv
│       ├── combined_class_distribution.csv
│       ├── combined_class_distribution_final.csv
│       └── test_class_distribution.csv
├── prod-run
│   ├── activate-prod.sh
│   └── app
│       ├── backend
│       │   ├── __init__.py
│       │   └── app
│       ├── frontend
│       │   ├── static
│       │   └── templates
│       ├── model_building
│       │   └── models
│       ├── run.py
│       └── saved_models
│           ├── class_indices.json
│           ├── cnn_history.npy
│           ├── cnn_model_best.h5
│           ├── cnn_model_final.h5
│           ├── cnn_model_final.keras
│           ├── conversion_log.json
│           ├── dumm_class_indices.json
│           ├── dumm_cnn_history.npy
│           ├── dumm_cnn_model_best.h5
│           ├── dumm_cnn_model_best.tflite
│           ├── dumm_cnn_model_final.h5
│           ├── dumm_cnn_savedmodel
│           ├── dumm_logs
│           ├── dumm_resnet50_history.npy
│           ├── dumm_resnet50_model_best.h5
│           ├── dumm_resnet50_model_best.tflite
│           ├── dumm_resnet50_model_final.h5
│           ├── dumm_resnet50_savedmodel
│           ├── dumm_resnet_class_indices.json
│           ├── dumm_resnet_history.png
│           ├── dumm_resnet_logs
│           ├── dumm_training_history.png
│           ├── dumm_yolo_class_indices.json
│           ├── logs
│           ├── resnet50_model_best.h5
│           ├── resnet_class_indices.json
│           ├── resnet_logs
│           ├── training_history.png
│           ├── yolo_class_indices.json
│           ├── yolo_confmat.png
│           ├── yolo_custom_history.png
│           ├── yolo_history.png
│           ├── yolov8_best.pt
│           └── yolov8_final.pt
├── pyproject.toml
├── requirements-prod.txt
├── requirements.txt
├── run.py
├── runs
│   └── classify
│       ├── dumm_yolov8n_waste
│       │   ├── args.yaml
│       │   ├── results.csv
│       │   └── weights
│       ├── dumm_yolov8n_waste2
│       │   ├── args.yaml
│       │   ├── results.csv
│       │   └── weights
│       ├── val
│       └── val2
│           ├── confusion_matrix.png
│           ├── confusion_matrix_normalized.png
│           ├── val_batch0_labels.jpg
│           └── val_batch0_pred.jpg
├── tests
└── uv.lock

58 directories, 117 files
```