// // Modern JS: Async/await, Error boundaries, Accessibility, Perf (debounce), PWA integration

// // Theme Management: LocalStorage persistence
// const themeToggle = document.getElementById('theme-toggle');
// const currentTheme = localStorage.getItem('theme') || (window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
// document.documentElement.setAttribute('data-theme', currentTheme);
// themeToggle.textContent = currentTheme === 'dark' ? '☀️' : '🌙';

// themeToggle.addEventListener('click', () => {
//     const newTheme = currentTheme === 'dark' ? 'light' : 'dark';
//     document.documentElement.setAttribute('data-theme', newTheme);
//     localStorage.setItem('theme', newTheme);
//     themeToggle.textContent = newTheme === 'dark' ? '☀️' : '🌙';
//     currentTheme = newTheme; // Update var
// });

// // Drag & Drop & File Handling: Enhanced with validation
// const dropZone = document.getElementById('drop-zone');
// const imageInput = document.getElementById('imageInput');
// const classifyBtn = document.getElementById('classify-btn');
// const useCacheInput = document.getElementById('use-cache');
// const preview = document.getElementById('preview');
// const loading = document.getElementById('loading');
// const resultsSection = document.getElementById('results');
// const classifyAnotherBtn = document.getElementById('classify-another');

// // Drag Events: Visual feedback
// ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
//     dropZone.addEventListener(eventName, preventDefaults, false);
// });

// function preventDefaults(e) {
//     e.preventDefault();
//     e.stopPropagation();
// }

// ['dragenter', 'dragover'].forEach(eventName => {
//     dropZone.addEventListener(eventName, () => dropZone.classList.add('dragover'), false);
// });

// ['dragleave', 'drop'].forEach(eventName => {
//     dropZone.addEventListener(eventName, () => dropZone.classList.remove('dragover'), false);
// });

// dropZone.addEventListener('drop', handleDrop, false);

// function handleDrop(e) {
//     const dt = e.dataTransfer;
//     const files = dt.files;
//     handleFiles(files);
// }

// // File Selection: Click or drop
// imageInput.addEventListener('change', (e) => handleFiles(e.target.files));

// function handleFiles(files) {
//     if (files.length > 0) {
//         const file = files[0];
//         if (file.type.startsWith('image/') && file.size <= 5 * 1024 * 1024) { // 5MB
//             const reader = new FileReader();
//             reader.onload = (e) => {
//                 preview.innerHTML = `
//                     <img src="${e.target.result}" alt="Uploaded waste image preview" loading="lazy">
//                     <p aria-label="File info">${file.name} (${(file.size / 1024).toFixed(1)} KB)</p>
//                 `;
//                 classifyBtn.disabled = false;
//                 classifyBtn.focus(); // Accessibility: Focus after enable
//             };
//             reader.readAsDataURL(file);
//             imageInput.files = files; // Sync for form
//         } else {
//             alert('Please select a valid image file under 5MB (JPG/PNG).');
//         }
//     }
// }

// // Form Submission: Async with loading/error states
// const uploadForm = document.getElementById('uploadForm');
// uploadForm.addEventListener('submit', async (e) => {
//     e.preventDefault();
    
//     const file = imageInput.files[0];
//     if (!file) return alert('Please select an image.'); // Edge case

//     // Show loading, hide results
//     loading.style.display = 'flex';
//     resultsSection.style.display = 'none';
//     preview.style.opacity = '0.5'; // Visual cue

//     try {
//         const formData = new FormData();
//         formData.append('file', file);
//         if (useCacheInput.checked) {
//             formData.append('use_cache', 'true'); // Though query param; form for simplicity
//         }

//         const response = await fetch('/predict?use_cache=' + useCacheInput.checked, {
//             method: 'POST',
//             body: formData
//         });

//         if (!response.ok) {
//             throw new Error(`HTTP ${response.status}: ${response.statusText}`);
//         }

//         const result = await response.json();

//         if (result.success) {
//             displayResults(result);
//             // Announce for screen readers
//             const announcement = document.createElement('div');
//             announcement.setAttribute('aria-live', 'polite');
//             announcement.textContent = `Predicted: ${result.predicted_class} with ${result.confidence}% confidence.`;
//             preview.appendChild(announcement); // Temp; remove after
//             setTimeout(() => announcement.remove(), 5000);
//         } else {
//             throw new Error(result.error || 'Unknown error');
//         }
//     } catch (error) {
//         console.error('Prediction error:', error);
//         alert(`Error: ${error.message}. Please try again or check console.`);
//         // Accessibility: Announce error
//         const errorDiv = document.createElement('div');
//         errorDiv.setAttribute('role', 'alert');
//         errorDiv.textContent = `Error: ${error.message}`;
//         errorDiv.style.cssText = 'color: red; padding: 1rem; background: #ffebee; border-radius: 0.5rem; margin: 1rem;';
//         uploadForm.after(errorDiv);
//         setTimeout(() => errorDiv.remove(), 5000);
//     } finally {
//         loading.style.display = 'none';
//         preview.style.opacity = '1';
//     }
// });

// // Display: Enhanced with bar update, top 5 only
// function displayResults(result) {
//     document.getElementById('predictedClass').textContent = result.predicted_class;
//     const confidenceSpan = document.getElementById('confidence');
//     confidenceSpan.textContent = `${result.confidence}%`;
//     const bar = document.getElementById('confidence-bar');
//     bar.style.width = `${result.confidence}%`;
//     bar.setAttribute('aria-valuenow', result.confidence);

//     // Top 5 sorted
//     const allPredictionsDiv = document.getElementById('allPredictions');
//     const sorted = Object.entries(result.all_predictions)
//         .sort(([,a], [,b]) => b - a)
//         .slice(0, 5); // Top 5 for brevity

//     allPredictionsDiv.innerHTML = '<h4>Top 5 Predictions:</h4>';
//     sorted.forEach(([className, conf], idx) => {
//         const item = document.createElement('div');
//         item.className = 'prediction-item';
//         item.setAttribute('tabindex', '0'); // Keyboard nav
//         item.innerHTML = `
//             <span>${className}</span>
//             <span>${(conf * 100).toFixed(2)}%</span>
//         `;
//         // ARIA: Live region for dynamic content
//         item.setAttribute('aria-label', `${className}: ${(conf * 100).toFixed(2)}% confidence`);
//         allPredictionsDiv.appendChild(item);
//     });

//     resultsSection.style.display = 'block';
//     resultsSection.scrollIntoView({ behavior: 'smooth' });
// }

// // Reset Form: Accessibility focus
// classifyAnotherBtn?.addEventListener('click', () => {
//     uploadForm.reset();
//     preview.innerHTML = '';
//     resultsSection.style.display = 'none';
//     imageInput.focus();
// });

// // Keyboard Shortcuts: Standout accessibility (e.g., Ctrl+Enter submit)
// document.addEventListener('keydown', (e) => {
//     if (e.ctrlKey && e.key === 'Enter' && !loading.style.display) {
//         uploadForm.dispatchEvent(new Event('submit'));
//     }
// });

// // Perf: Debounce resize if needed (not here); Error boundaries via try-catch above
// // PWA: Already registered; Add offline handling if sw.js exists
// window.addEventListener('offline', () => {
//     alert('Offline mode: Predictions unavailable. Connect to classify.');
// });


/**
 * Multi-Model Waste Classifier Frontend
 * Enhanced with robust error handling, accessibility, and model switching
 */

// Theme Management
const themeToggle = document.getElementById('theme-toggle');
let currentTheme = localStorage.getItem('theme') || 
                   (window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');

document.documentElement.setAttribute('data-theme', currentTheme);
themeToggle.textContent = currentTheme === 'dark' ? '☀️' : '🌙';

themeToggle.addEventListener('click', () => {
    currentTheme = currentTheme === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', currentTheme);
    localStorage.setItem('theme', currentTheme);
    themeToggle.textContent = currentTheme === 'dark' ? '☀️' : '🌙';
});

// DOM Elements
const dropZone = document.getElementById('drop-zone');
const imageInput = document.getElementById('imageInput');
const modelSelect = document.getElementById('model-select');
const classifyBtn = document.getElementById('classify-btn');
const useCacheInput = document.getElementById('use-cache');
const preview = document.getElementById('preview');
const loading = document.getElementById('loading');
const loadingModel = document.getElementById('loading-model');
const resultsSection = document.getElementById('results');
const classifyAnotherBtn = document.getElementById('classify-another');
const tryDifferentModelBtn = document.getElementById('try-different-model');
const uploadForm = document.getElementById('uploadForm');

// State management
let currentFile = null;
let currentModelType = null;

// Drag & Drop Event Handlers
['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
    dropZone.addEventListener(eventName, preventDefaults, false);
});

function preventDefaults(e) {
    e.preventDefault();
    e.stopPropagation();
}

['dragenter', 'dragover'].forEach(eventName => {
    dropZone.addEventListener(eventName, () => {
        dropZone.classList.add('dragover');
    }, false);
});

['dragleave', 'drop'].forEach(eventName => {
    dropZone.addEventListener(eventName, () => {
        dropZone.classList.remove('dragover');
    }, false);
});

dropZone.addEventListener('drop', handleDrop, false);

function handleDrop(e) {
    const dt = e.dataTransfer;
    const files = dt.files;
    handleFiles(files);
}

// File Selection
imageInput.addEventListener('change', (e) => handleFiles(e.target.files));

// Model Selection Handler
modelSelect.addEventListener('change', (e) => {
    const selectedOption = e.target.options[e.target.selectedIndex];
    currentModelType = selectedOption.dataset.type;
    
    // Show model info
    if (selectedOption.value) {
        showNotification(`Selected: ${selectedOption.text}`, 'info');
    }
    
    // Enable classify button if file is loaded
    if (currentFile && modelSelect.value) {
        classifyBtn.disabled = false;
    }
});

function validateFile(file) {
    const validTypes = ['image/jpeg', 'image/jpg', 'image/png'];
    const maxSize = 5 * 1024 * 1024; // 5MB
    
    if (!validTypes.includes(file.type)) {
        return {
            valid: false,
            error: 'Invalid file type. Please upload JPG or PNG image.'
        };
    }
    
    if (file.size > maxSize) {
        return {
            valid: false,
            error: 'File too large. Maximum size is 5MB.'
        };
    }
    
    return { valid: true };
}

function handleFiles(files) {
    if (files.length === 0) return;
    
    const file = files[0];
    const validation = validateFile(file);
    
    if (!validation.valid) {
        showNotification(validation.error, 'error');
        return;
    }
    
    currentFile = file;
    
    const reader = new FileReader();
    reader.onload = (e) => {
        preview.innerHTML = `
            <div class="preview-wrapper">
                <img src="${e.target.result}" 
                     alt="Uploaded waste image preview" 
                     loading="lazy"
                     class="preview-image">
                <div class="file-info">
                    <p class="file-name">${file.name}</p>
                    <p class="file-size">${(file.size / 1024).toFixed(1)} KB</p>
                </div>
            </div>
        `;
        
        // Enable classify button if model selected
        if (modelSelect.value) {
            classifyBtn.disabled = false;
            classifyBtn.focus();
        } else {
            showNotification('Please select a model first', 'warning');
            modelSelect.focus();
        }
    };
    
    reader.onerror = () => {
        showNotification('Failed to read file. Please try again.', 'error');
    };
    
    reader.readAsDataURL(file);
}

// Form Submission
uploadForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    
    if (!currentFile) {
        showNotification('Please select an image first', 'warning');
        return;
    }
    
    if (!modelSelect.value) {
        showNotification('Please select a model', 'warning');
        modelSelect.focus();
        return;
    }
    
    await runPrediction();
});

async function runPrediction() {
    // Show loading state
    loading.style.display = 'flex';
    resultsSection.style.display = 'none';
    preview.style.opacity = '0.5';
    classifyBtn.disabled = true;
    
    const selectedModel = modelSelect.options[modelSelect.selectedIndex];
    loadingModel.textContent = `(${selectedModel.text})`;
    
    const startTime = performance.now();
    
    try {
        const formData = new FormData();
        formData.append('file', currentFile);
        
        const useCache = useCacheInput.checked;
        const modelName = modelSelect.value;
        
        const response = await fetch(`/predict?model_name=${modelName}&use_cache=${useCache}`, {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));
            throw new Error(errorData.error || `HTTP ${response.status}: ${response.statusText}`);
        }
        
        const result = await response.json();
        
        if (result.success) {
            const endTime = performance.now();
            const clientTime = Math.round(endTime - startTime);
            
            displayResults(result, clientTime);
            announceResult(result);
        } else {
            throw new Error(result.error || 'Prediction failed');
        }
        
    } catch (error) {
        console.error('Prediction error:', error);
        showNotification(`Error: ${error.message}`, 'error');
        
        // Show error in results section
        resultsSection.innerHTML = `
            <div class="error-card" role="alert">
                <h3>❌ Prediction Failed</h3>
                <p>${error.message}</p>
                <p class="error-help">Try selecting a different model or check your image.</p>
            </div>
        `;
        resultsSection.style.display = 'block';
        
    } finally {
        loading.style.display = 'none';
        preview.style.opacity = '1';
        classifyBtn.disabled = false;
    }
}

function displayResults(result, clientTime) {
    // Update model badge
    const modelBadge = document.getElementById('model-badge');
    const modelUsedName = document.getElementById('model-used-name');
    const modelUsedType = document.getElementById('model-used-type');
    
    modelUsedName.textContent = modelSelect.options[modelSelect.selectedIndex].text;
    modelUsedType.textContent = result.model_type.toUpperCase();
    modelUsedType.className = `badge badge-${result.model_type}`;
    
    // Update primary prediction
    const predictedClass = document.getElementById('predictedClass');
    const confidence = document.getElementById('confidence');
    const confidenceBar = document.getElementById('confidence-bar');
    
    predictedClass.textContent = result.predicted_class;
    confidence.textContent = `${result.confidence}%`;
    confidenceBar.style.width = `${result.confidence}%`;
    confidenceBar.setAttribute('aria-valuenow', result.confidence);
    
    // Set confidence bar color
    if (result.confidence >= 80) {
        confidenceBar.style.backgroundColor = '#4caf50';
    } else if (result.confidence >= 50) {
        confidenceBar.style.backgroundColor = '#ff9800';
    } else {
        confidenceBar.style.backgroundColor = '#f44336';
    }
    
    // Update stats
    document.getElementById('processing-time').textContent = 
        `${result.processing_time_ms || clientTime}ms`;
    document.getElementById('cache-status').textContent = 
        result.from_cache ? '✓ Cached' : '✗ Fresh';
    
    // Display based on model type
    if (result.model_type === 'yolo') {
        displayYOLOResults(result);
    } else {
        displayTFLiteResults(result);
    }
    
    // Show results
    resultsSection.style.display = 'block';
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function displayYOLOResults(result) {
    // Hide TFLite predictions
    document.getElementById('allPredictions').style.display = 'none';
    
    // Show YOLO detections
    const yoloSection = document.getElementById('yolo-detections');
    const detectionCount = document.getElementById('detection-count');
    const detectionsList = document.getElementById('detections-list');
    
    yoloSection.style.display = 'block';
    detectionCount.textContent = result.total_objects || 0;
    
    if (result.detections && result.detections.length > 0) {
        detectionsList.innerHTML = result.detections.map((det, idx) => `
            <div class="detection-item" tabindex="0">
                <span class="detection-label">${det.class}</span>
                <span class="detection-confidence">${(det.confidence * 100).toFixed(1)}%</span>
                <span class="detection-bbox">Box: [${det.bbox.map(v => v.toFixed(0)).join(', ')}]</span>
            </div>
        `).join('');
    } else {
        detectionsList.innerHTML = '<p class="no-detections">No objects detected in image</p>';
    }
}

function displayTFLiteResults(result) {
    // Show TFLite predictions
    document.getElementById('allPredictions').style.display = 'block';
    document.getElementById('yolo-detections').style.display = 'none';
    
    const allPredictionsDiv = document.getElementById('allPredictions');
    
    if (result.all_predictions) {
        const sorted = Object.entries(result.all_predictions)
            .sort(([, a], [, b]) => b - a)
            .slice(0, 5);
        
        allPredictionsDiv.innerHTML = '<h4>Top 5 Predictions:</h4>';
        
        sorted.forEach(([className, conf]) => {
            const percentage = (conf * 100).toFixed(2);
            const item = document.createElement('div');
            item.className = 'prediction-item';
            item.setAttribute('tabindex', '0');
            item.innerHTML = `
                <span class="prediction-label">${className}</span>
                <span class="prediction-bar-container">
                    <span class="prediction-bar" style="width: ${percentage}%"></span>
                </span>
                <span class="prediction-value">${percentage}%</span>
            `;
            item.setAttribute('aria-label', `${className}: ${percentage}% confidence`);
            allPredictionsDiv.appendChild(item);
        });
    }
}

function announceResult(result) {
    // Accessibility: Announce for screen readers
    const announcement = document.createElement('div');
    announcement.setAttribute('aria-live', 'polite');
    announcement.setAttribute('role', 'status');
    announcement.className = 'sr-only';
    announcement.textContent = `Prediction complete. ${result.predicted_class} detected with ${result.confidence}% confidence.`;
    document.body.appendChild(announcement);
    setTimeout(() => announcement.remove(), 3000);
}

function showNotification(message, type = 'info') {
    const notification = document.createElement('div');
    notification.className = `notification notification-${type}`;
    notification.setAttribute('role', type === 'error' ? 'alert' : 'status');
    notification.setAttribute('aria-live', type === 'error' ? 'assertive' : 'polite');
    
    const icon = {
        'info': 'ℹ️',
        'success': '✅',
        'warning': '⚠️',
        'error': '❌'
    }[type] || 'ℹ️';
    
    notification.innerHTML = `
        <span class="notification-icon">${icon}</span>
        <span class="notification-message">${message}</span>
    `;
    
    document.body.appendChild(notification);
    
    // Auto-remove after 5 seconds
    setTimeout(() => {
        notification.style.opacity = '0';
        setTimeout(() => notification.remove(), 300);
    }, 5000);
}

// Reset Form Handlers
classifyAnotherBtn?.addEventListener('click', () => {
    resetForm();
    imageInput.focus();
});

tryDifferentModelBtn?.addEventListener('click', () => {
    resultsSection.style.display = 'none';
    modelSelect.focus();
    showNotification('Select a different model to re-classify', 'info');
});

function resetForm() {
    uploadForm.reset();
    preview.innerHTML = '';
    resultsSection.style.display = 'none';
    currentFile = null;
    classifyBtn.disabled = true;
}

// Keyboard Shortcuts
document.addEventListener('keydown', (e) => {
    // Ctrl+Enter or Cmd+Enter to submit
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && currentFile && modelSelect.value) {
        e.preventDefault();
        runPrediction();
    }
    
    // Escape to reset
    if (e.key === 'Escape' && resultsSection.style.display === 'block') {
        resetForm();
    }
});

// Offline Detection
window.addEventListener('offline', () => {
    showNotification('You are offline. Predictions unavailable until connection is restored.', 'warning');
});

window.addEventListener('online', () => {
    showNotification('Connection restored. You can now classify images.', 'success');
});

// Check model availability on load
async function checkModelsAvailability() {
    try {
        const response = await fetch('/api/models');
        const data = await response.json();
        
        // Update model select options based on availability
        data.models.forEach(model => {
            const option = modelSelect.querySelector(`option[value="${model.id}"]`);
            if (option && !model.available) {
                option.disabled = true;
                option.textContent += ' (Unavailable)';
            }
        });
    } catch (error) {
        console.warn('Could not check model availability:', error);
    }
}

// Initialize on page load
document.addEventListener('DOMContentLoaded', () => {
    checkModelsAvailability();
    
    // Auto-focus model select if no model chosen
    if (!modelSelect.value) {
        modelSelect.focus();
    }
});

// Performance monitoring
if ('performance' in window) {
    window.addEventListener('load', () => {
        const perfData = performance.getEntriesByType('navigation')[0];
        console.log(`Page load time: ${perfData.loadEventEnd - perfData.fetchStart}ms`);
    });
}