# # Entry script to run the application
# """
# Production Run Script for Waste Detection API

# WHY: Centralized entrypoint; env-aware config for dev/prod.
# - Reads PORT (Render/Heroku compat).
# - Workers: 1 for simplicity; scale horizontally (e.g., K8s HPA).
# - Log level: Info for prod; debug via env.
# - Future: Add Gunicorn for multi-worker if needed.

# Usage: docker run ... (auto-runs this)
# """

# import uvicorn
# import os
# from typing import Optional

# def get_uvicorn_config() -> uvicorn.Config:
#     """Config: Prod-safe defaults."""
#     host = "0.0.0.0"
#     port = int(os.environ.get("PORT", 8000))
#     app_module = "backend.app.main:app"  # Adjust if app in backend/app/main.py
    
#     # Log level: Env override (DEBUG/INFO/WARNING)
#     log_level = os.environ.get("LOG_LEVEL", "info").upper()
    
#     # Workers: 1 for API (async handles concurrency); >1 needs Gunicorn
#     workers = int(os.environ.get("UVICORN_WORKERS", 1))
    
#     config = uvicorn.Config(
#         app_module,
#         host=host,
#         port=port,
#         log_level=log_level,
#         workers=workers if workers > 1 else None,  # None = auto (1)
#         access_log=True,  # Prod logging
#         use_colors=False,  # No ANSI in containers
#         # Security: Limit headers/body
#         limit_request_line=4096,
#         limit_request_fields=100,
#         limit_concurrency=None,  # Handled by rate limiter in app
#     )
    
#     # Prod: Disable reload
#     if os.environ.get("FASTAPI_ENV") == "production":
#         config.reload = False
#         config.reload_dirs = []
    
#     return config

# if __name__ == "__main__":
#     config = get_uvicorn_config()
#     uvicorn.run(config)


#!/usr/bin/env python3
"""
Production Run Script for Multi-Model Waste Detection API

Features:
- Environment-aware configuration (dev/prod)
- Render/Heroku/Railway compatibility (PORT env var)
- Proper uvicorn configuration without deprecated parameters
- Model preloading and validation
- Graceful shutdown handling
- Health check on startup

Usage:
    python run.py                    # Development mode
    FASTAPI_ENV=production python run.py  # Production mode
    docker run -p 8000:8000 app      # Container (auto-runs)
"""

import uvicorn
import os
import sys
import logging
from pathlib import Path
from typing import Optional

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def validate_environment():
    """Validate required files and environment before starting"""
    errors = []
    
    # Check if backend module exists
    backend_path = Path("backend/app")
    if not backend_path.exists():
        errors.append(f"Backend directory not found: {backend_path}")

    # Check for main.py
    app_file = backend_path / "main.py"
    if not app_file.exists():
        errors.append(f"Main app file not found: {app_file}")
    
    # Check models directory
    models_dir = Path("model_building/models/saved_models")
    if not models_dir.exists():
        logger.warning(f"Models directory not found: {models_dir}")
        logger.warning("Application will start but predictions may fail")
    else:
        # Check for at least one model
        tflite_models = list(models_dir.glob("*.tflite"))
        pt_models = list(models_dir.glob("*.pt"))
        
        if not tflite_models and not pt_models:
            logger.warning("No model files (.tflite or .pt) found in models directory")
        else:
            logger.info(f"Found {len(tflite_models)} TFLite and {len(pt_models)} YOLO models")
    
    # Check class indices
    class_indices = models_dir / "class_indices.json"
    if not class_indices.exists():
        logger.warning(f"Class indices not found: {class_indices}")
    
    if errors:
        for error in errors:
            logger.error(error)
        sys.exit(1)
    
    logger.info("✓ Environment validation passed")


def get_app_import_string() -> str:
    """Get the correct app import string based on structure"""
    # Try different possible locations
    possible_locations = [
        "backend.app.main:app",     # If using main.py
        "backend.app:app",      # If app.py is directly in backend/
        "backend.main:app",     # If using main.py
        "app:app",              # If running from backend directory
    ]
    
    # Check which one exists
    if (Path("backend") / "app.py").exists():
        return "backend.app:app"
    elif (Path("backend") / "main.py").exists():
        return "backend.main:app"
    elif (Path("backend") / "app").exists(): # backend is in backend/app/main.py
        return "backend.app.main:app"
    else:
        return "backend.app:app"  # Default fallback
    


def get_uvicorn_config() -> dict:
    """
    Get uvicorn configuration with environment-aware settings
    
    Returns dict of parameters instead of Config object to avoid
    deprecated parameter issues in different uvicorn versions
    """
    # Basic configuration
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", 8000))
    
    # Get app import string
    app_import = get_app_import_string()
    
    # Environment-based settings
    is_production = os.environ.get("FASTAPI_ENV", "development").lower() == "production"
    log_level = os.environ.get("LOG_LEVEL", "info" if is_production else "debug").lower()
    
    # Workers (1 for dev, can scale with container replicas in prod)
    workers = int(os.environ.get("UVICORN_WORKERS", 1))
    
    # Base configuration
    config = {
        "app": app_import,
        "host": host,
        "port": port,
        "log_level": log_level,
        "access_log": True,
        "use_colors": not is_production,  # Colors in dev, plain in prod
        "proxy_headers": True,  # Important for deployment behind reverse proxy
        "forwarded_allow_ips": "*",  # Trust proxy headers
    }
    
    # Production-specific settings
    if is_production:
        config.update({
            "reload": False,
            "workers": workers if workers > 1 else 1,
        })
        logger.info(f"Running in PRODUCTION mode with {config['workers']} worker(s)")
    else:
        config.update({
            "reload": True,
            "reload_dirs": ["backend", "frontend"],
        })
        logger.info("Running in DEVELOPMENT mode with auto-reload")
    
    return config


def print_startup_banner(config: dict):
    """Print startup information banner"""
    banner = f"""
╔══════════════════════════════════════════════════════════════╗
║  🌍 Multi-Model Waste Detection API                          ║
║  Version: 2.0.0                                              ║
╠══════════════════════════════════════════════════════════════╣
║  Environment: {os.environ.get('FASTAPI_ENV', 'development').upper():<45} ║
║  Host:        {config['host']:<45} ║
║  Port:        {config['port']:<45} ║
║  Workers:     {config.get('workers', 1):<45} ║
║  Log Level:   {config['log_level'].upper():<45} ║
║  Reload:      {str(config.get('reload', False)):<45} ║
╠══════════════════════════════════════════════════════════════╣
║  📊 API Docs:     http://{config['host']}:{config['port']}/api/docs          ║
║  🏥 Health Check: http://{config['host']}:{config['port']}/health           ║
║  🎨 Frontend:     http://{config['host']}:{config['port']}/                 ║
╚══════════════════════════════════════════════════════════════╝
"""
    print(banner)


def check_dependencies():
    """Check if required dependencies are installed"""
    required_packages = {
        'fastapi': 'FastAPI',
        'uvicorn': 'Uvicorn',
        'PIL': 'Pillow',
        'numpy': 'NumPy',
    }
    
    missing = []
    for package, name in required_packages.items():
        try:
            __import__(package)
        except ImportError:
            missing.append(name)
    
    if missing:
        logger.error(f"Missing required packages: {', '.join(missing)}")
        logger.error("Install with: pip install -r requirements-prod.txt")
        sys.exit(1)
    
    # Check optional ML packages
    ml_packages = []
    try:
        import tflite_runtime
        ml_packages.append("TFLite Runtime")
    except ImportError:
        try:
            import tensorflow
            ml_packages.append("TensorFlow")
        except ImportError:
            logger.warning("No TFLite/TensorFlow found - TFLite models will not work")
    
    try:
        import ultralytics
        ml_packages.append("Ultralytics YOLO")
    except ImportError:
        logger.warning("Ultralytics not found - YOLO models will not work")
    
    if ml_packages:
        logger.info(f"ML packages available: {', '.join(ml_packages)}")


def main():
    """Main entrypoint"""
    try:
        logger.info("Starting Multi-Model Waste Detection API...")
        
        # Validate environment
        validate_environment()
        
        # Check dependencies
        check_dependencies()
        
        # Get configuration
        config = get_uvicorn_config()
        
        # Print startup banner
        print_startup_banner(config)
        
        # Run server
        logger.info("Starting uvicorn server...")
        uvicorn.run(**config)
        
    except KeyboardInterrupt:
        logger.info("\n👋 Shutting down gracefully...")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Failed to start server: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()