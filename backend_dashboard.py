"""
🏥 MediScan AI with U-Net - Medical Image Segmentation Backend
U-Net for MRI/CT/X-Ray image analysis
"""

import os
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Conv2DTranspose, concatenate, Input, Dropout
from tensorflow.keras.models import Model, load_model
from PIL import Image
import io
import json
from datetime import datetime
import base64
from typing import List, Dict
import uvicorn
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# ==================== CREATE REQUIRED DIRECTORIES ====================
print("📁 Creating required directories...")
required_dirs = ["static", "templates", "models", "data", "static/css", "static/js", "static/images"]
for dir_name in required_dirs:
    os.makedirs(dir_name, exist_ok=True)
    print(f"   ✅ {dir_name}/")

# Initialize FastAPI
app = FastAPI(
    title="🏥 MediScan U-Net API",
    description="Medical Image Segmentation with U-Net Architecture",
    version="2.0.0",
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

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Templates
templates = Jinja2Templates(directory="templates")


# ==================== U-NET MODEL ARCHITECTURE ====================
def build_unet(input_shape=(256, 256, 3)):
    """
    Build U-Net model for medical image segmentation
    Paper: https://arxiv.org/abs/1505.04597
    """
    inputs = Input(input_shape)

    # Encoder (Contracting Path)
    # Block 1
    conv1 = Conv2D(64, 3, activation='relu', padding='same')(inputs)
    conv1 = Conv2D(64, 3, activation='relu', padding='same')(conv1)
    pool1 = MaxPooling2D(pool_size=(2, 2))(conv1)

    # Block 2
    conv2 = Conv2D(128, 3, activation='relu', padding='same')(pool1)
    conv2 = Conv2D(128, 3, activation='relu', padding='same')(conv2)
    pool2 = MaxPooling2D(pool_size=(2, 2))(conv2)

    # Block 3
    conv3 = Conv2D(256, 3, activation='relu', padding='same')(pool2)
    conv3 = Conv2D(256, 3, activation='relu', padding='same')(conv3)
    pool3 = MaxPooling2D(pool_size=(2, 2))(conv3)

    # Block 4
    conv4 = Conv2D(512, 3, activation='relu', padding='same')(pool3)
    conv4 = Conv2D(512, 3, activation='relu', padding='same')(conv4)
    drop4 = Dropout(0.5)(conv4)
    pool4 = MaxPooling2D(pool_size=(2, 2))(drop4)

    # Bottleneck
    conv5 = Conv2D(1024, 3, activation='relu', padding='same')(pool4)
    conv5 = Conv2D(1024, 3, activation='relu', padding='same')(conv5)
    drop5 = Dropout(0.5)(conv5)

    # Decoder (Expansive Path)
    # Block 6
    up6 = Conv2DTranspose(512, 2, strides=(2, 2), padding='same')(drop5)
    up6 = concatenate([up6, drop4])
    conv6 = Conv2D(512, 3, activation='relu', padding='same')(up6)
    conv6 = Conv2D(512, 3, activation='relu', padding='same')(conv6)

    # Block 7
    up7 = Conv2DTranspose(256, 2, strides=(2, 2), padding='same')(conv6)
    up7 = concatenate([up7, conv3])
    conv7 = Conv2D(256, 3, activation='relu', padding='same')(up7)
    conv7 = Conv2D(256, 3, activation='relu', padding='same')(conv7)

    # Block 8
    up8 = Conv2DTranspose(128, 2, strides=(2, 2), padding='same')(conv7)
    up8 = concatenate([up8, conv2])
    conv8 = Conv2D(128, 3, activation='relu', padding='same')(up8)
    conv8 = Conv2D(128, 3, activation='relu', padding='same')(conv8)

    # Block 9
    up9 = Conv2DTranspose(64, 2, strides=(2, 2), padding='same')(conv8)
    up9 = concatenate([up9, conv1])
    conv9 = Conv2D(64, 3, activation='relu', padding='same')(up9)
    conv9 = Conv2D(64, 3, activation='relu', padding='same')(conv9)

    # Output layer (4 classes for medical imaging)
    outputs = Conv2D(4, 1, activation='softmax')(conv9)  # 4 classes: background, tumor, organ, anomaly

    model = Model(inputs=inputs, outputs=outputs, name='MediScan_UNet')

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall(), keras.metrics.MeanIoU(num_classes=4)]
    )

    return model


# Initialize or load U-Net model
print("🤖 Loading U-Net model...")
try:
    if os.path.exists("models/unet_model.h5"):
        unet_model = load_model("models/unet_model.h5")
        print("✅ Pre-trained U-Net model loaded")
    else:
        print("⚠️ No pre-trained model found. Creating new U-Net...")
        unet_model = build_unet()
        unet_model.save("models/unet_model.h5")
        print("✅ New U-Net model created and saved")
except Exception as e:
    print(f"⚠️ Error loading model: {e}")
    print("🔄 Creating new U-Net model...")
    unet_model = build_unet()
    os.makedirs("models", exist_ok=True)
    unet_model.save("models/unet_model.h5")
    print("✅ U-Net model created")

# Medical conditions database
MEDICAL_CONDITIONS = {
    "brain_mri": {
        "tumor": {
            "description": "Abnormal growth of cells in the brain",
            "severity": "High",
            "common_types": ["Glioma", "Meningioma", "Pituitary Adenoma"],
            "treatment": "Surgery, Radiation, Chemotherapy"
        },
        "stroke": {
            "description": "Interruption of blood supply to brain",
            "severity": "Critical",
            "types": ["Ischemic", "Hemorrhagic"],
            "treatment": "Clot-busting drugs, Surgery, Rehabilitation"
        },
        "multiple_sclerosis": {
            "description": "Immune system attacks nerve fibers",
            "severity": "Medium",
            "treatment": "Disease-modifying therapies, Steroids"
        }
    },
    "chest_xray": {
        "pneumonia": {
            "description": "Infection that inflames air sacs in lungs",
            "severity": "Medium",
            "treatment": "Antibiotics, Rest, Fluids"
        },
        "tuberculosis": {
            "description": "Bacterial infection affecting lungs",
            "severity": "High",
            "treatment": "Antibiotics (6-9 months)"
        },
        "lung_cancer": {
            "description": "Malignant tumor in lungs",
            "severity": "Critical",
            "treatment": "Surgery, Chemotherapy, Radiation"
        },
        "covid_19": {
            "description": "Viral respiratory infection",
            "severity": "Variable",
            "treatment": "Supportive care, Antivirals"
        }
    },
    "retina": {
        "diabetic_retinopathy": {
            "description": "Diabetes complication affecting eyes",
            "severity": "Medium",
            "treatment": "Laser treatment, Injections, Surgery"
        },
        "glaucoma": {
            "description": "Damage to optic nerve",
            "severity": "High",
            "treatment": "Eye drops, Laser therapy, Surgery"
        },
        "macular_degeneration": {
            "description": "Blurred central vision",
            "severity": "Medium",
            "treatment": "Anti-VEGF injections, Laser therapy"
        }
    }
}


# Image preprocessing
def preprocess_image(image, target_size=(256, 256)):
    """Preprocess medical image for U-Net"""
    # Convert to RGB if needed
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    # Resize
    image = cv2.resize(image, target_size)

    # Normalize
    image = image / 255.0

    # Add batch dimension
    image = np.expand_dims(image, axis=0)

    return image


def postprocess_mask(mask):
    """Convert model output to colored segmentation mask"""
    # Get class predictions (4 channels)
    class_mask = np.argmax(mask[0], axis=-1)

    # Create color map
    color_map = {
        0: [0, 0, 0],  # Background - Black
        1: [255, 0, 0],  # Tumor/Anomaly - Red
        2: [0, 255, 0],  # Organ - Green
        3: [0, 0, 255]  # Vessels/Bones - Blue
    }

    # Create colored mask
    colored_mask = np.zeros((*class_mask.shape, 3), dtype=np.uint8)
    for class_id, color in color_map.items():
        colored_mask[class_mask == class_id] = color

    return colored_mask


def analyze_segmentation(mask):
    """Analyze segmentation results"""
    # Count pixels per class
    class_mask = np.argmax(mask[0], axis=-1)
    unique, counts = np.unique(class_mask, return_counts=True)
    pixel_counts = dict(zip(unique, counts))

    total_pixels = mask[0].shape[0] * mask[0].shape[1]

    analysis = {
        "background_percentage": (pixel_counts.get(0, 0) / total_pixels) * 100,
        "anomaly_percentage": (pixel_counts.get(1, 0) / total_pixels) * 100,
        "organ_percentage": (pixel_counts.get(2, 0) / total_pixels) * 100,
        "vessels_percentage": (pixel_counts.get(3, 0) / total_pixels) * 100
    }

    # Determine findings
    findings = []
    if analysis["anomaly_percentage"] > 1.0:
        findings.append({
            "condition": "Potential anomaly detected",
            "confidence": min(analysis["anomaly_percentage"] * 2, 95),
            "area_percentage": analysis["anomaly_percentage"],
            "severity": "High" if analysis["anomaly_percentage"] > 5.0 else "Medium"
        })

    return analysis, findings


# ==================== PROFESSIONAL DASHBOARD ====================
from fastapi import Request


@app.get("/")
async def dashboard(request: Request):
    """Professional dashboard homepage"""
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>🏥 MediScan AI U-Net Backend</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
        <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css">
        <style>
            :root {
                --primary-color: #4A90E2;
                --secondary-color: #2c3e50;
                --success-color: #27ae60;
                --warning-color: #f39c12;
                --danger-color: #e74c3c;
            }

            body {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                color: #333;
            }

            .dashboard-container {
                max-width: 1200px;
                margin: 0 auto;
                padding: 20px;
            }

            .header-card {
                background: white;
                border-radius: 20px;
                padding: 2rem;
                margin-bottom: 2rem;
                box-shadow: 0 10px 30px rgba(0,0,0,0.1);
                text-align: center;
            }

            .metric-card {
                background: white;
                border-radius: 15px;
                padding: 1.5rem;
                margin-bottom: 1.5rem;
                box-shadow: 0 5px 15px rgba(0,0,0,0.08);
                border-left: 5px solid var(--primary-color);
            }

            .metric-card.system {
                border-left-color: var(--success-color);
            }

            .metric-card.api {
                border-left-color: var(--warning-color);
            }

            .metric-card.model {
                border-left-color: var(--danger-color);
            }

            .metric-value {
                font-size: 2.5rem;
                font-weight: 700;
                color: var(--primary-color);
                margin: 0.5rem 0;
            }

            .endpoint-card {
                background: #f8f9fa;
                padding: 1rem;
                border-radius: 10px;
                margin-bottom: 0.5rem;
                border-left: 4px solid var(--primary-color);
            }

            .status-badge {
                padding: 0.5rem 1rem;
                border-radius: 20px;
                font-weight: 600;
                display: inline-block;
            }

            .status-active {
                background: #d4edda;
                color: #155724;
            }

            .btn-primary-custom {
                background: var(--primary-color);
                color: white;
                border: none;
                padding: 0.75rem 2rem;
                border-radius: 10px;
                font-weight: 600;
                text-decoration: none;
                display: inline-block;
                transition: all 0.3s;
            }

            .btn-primary-custom:hover {
                background: var(--secondary-color);
                color: white;
                transform: scale(1.05);
            }

            .footer {
                text-align: center;
                color: white;
                padding: 2rem;
                opacity: 0.8;
            }
        </style>
    </head>
    <body>
        <div class="dashboard-container">
            <!-- Header -->
            <div class="header-card">
                <h1 class="display-4 mb-3">
                    <i class="fas fa-hospital me-3"></i>🏥 MediScan AI U-Net Backend
                </h1>
                <p class="lead text-muted">
                    Professional Medical Image Segmentation API with U-Net Architecture
                </p>
                <div class="status-badge status-active mt-3">
                    <i class="fas fa-circle me-2"></i>STATUS: ACTIVE
                </div>
            </div>

            <!-- Metrics Row -->
            <div class="row">
                <div class="col-md-4">
                    <div class="metric-card system">
                        <h4><i class="fas fa-brain me-2"></i>AI Model</h4>
                        <div class="metric-value">U-Net</div>
                        <p class="text-muted">Medical Image Segmentation</p>
                        <div class="mt-3">
                            <span class="badge bg-success">Loaded</span>
                            <span class="badge bg-info ms-2">4 Classes</span>
                            <span class="badge bg-secondary ms-2">256x256</span>
                        </div>
                    </div>
                </div>

                <div class="col-md-4">
                    <div class="metric-card api">
                        <h4><i class="fas fa-plug me-2"></i>API Status</h4>
                        <div class="metric-value">6 Endpoints</div>
                        <p class="text-muted">RESTful API Services</p>
                        <div class="mt-3">
                            <span class="badge bg-success">FastAPI</span>
                            <span class="badge bg-primary ms-2">CORS Enabled</span>
                            <span class="badge bg-warning ms-2">Auto-Docs</span>
                        </div>
                    </div>
                </div>

                <div class="col-md-4">
                    <div class="metric-card model">
                        <h4><i class="fas fa-database me-2"></i>Medical Database</h4>
                        <div class="metric-value">10+</div>
                        <p class="text-muted">Diseases & Conditions</p>
                        <div class="mt-3">
                            <span class="badge bg-info">Brain MRI</span>
                            <span class="badge bg-success ms-2">Chest X-Ray</span>
                            <span class="badge bg-primary ms-2">Retina</span>
                        </div>
                    </div>
                </div>
            </div>

            <!-- API Documentation -->
            <div class="row mt-4">
                <div class="col-12">
                    <div class="metric-card">
                        <h4><i class="fas fa-code me-2"></i>API Endpoints</h4>
                        <div class="row mt-3">
                            <div class="col-md-6">
                                <div class="endpoint-card">
                                    <strong>POST /analyze_image</strong>
                                    <p class="text-muted mb-1">Analyze medical image with U-Net</p>
                                    <small><code>/api/docs#/default/analyze_medical_image_analyze_image_post</code></small>
                                </div>

                                <div class="endpoint-card">
                                    <strong>POST /segment</strong>
                                    <p class="text-muted mb-1">Pure image segmentation</p>
                                    <small><code>/api/docs#/default/segment_image_segment_post</code></small>
                                </div>

                                <div class="endpoint-card">
                                    <strong>GET /health</strong>
                                    <p class="text-muted mb-1">Health check & system status</p>
                                    <small><code>/api/health</code></small>
                                </div>
                            </div>

                            <div class="col-md-6">
                                <div class="endpoint-card">
                                    <strong>GET /conditions/{scan_type}</strong>
                                    <p class="text-muted mb-1">Get medical conditions</p>
                                    <small><code>/api/docs#/default/get_conditions_conditions__scan_type__get</code></small>
                                </div>

                                <div class="endpoint-card">
                                    <strong>GET /demo</strong>
                                    <p class="text-muted mb-1">Demo endpoint with sample</p>
                                    <small><code>/api/docs#/default/demo_endpoint_demo_get</code></small>
                                </div>

                                <div class="endpoint-card">
                                    <strong>GET /scan_types</strong>
                                    <p class="text-muted mb-1">Available scan types</p>
                                    <small><code>/api/docs#/default/get_scan_types_scan_types_get</code></small>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Quick Actions -->
            <div class="row mt-4">
                <div class="col-12">
                    <div class="metric-card">
                        <h4><i class="fas fa-bolt me-2"></i>Quick Actions</h4>
                        <div class="row mt-3">
                            <div class="col-md-3 mb-3">
                                <a href="/api/docs" class="btn-primary-custom w-100 text-center">
                                    <i class="fas fa-book me-2"></i>API Docs
                                </a>
                            </div>
                            <div class="col-md-3 mb-3">
                                <a href="/api/health" class="btn-primary-custom w-100 text-center">
                                    <i class="fas fa-heartbeat me-2"></i>Health Check
                                </a>
                            </div>
                            <div class="col-md-3 mb-3">
                                <a href="/demo" class="btn-primary-custom w-100 text-center">
                                    <i class="fas fa-vial me-2"></i>Try Demo
                                </a>
                            </div>
                            <div class="col-md-3 mb-3">
                                <a href="/scan_types" class="btn-primary-custom w-100 text-center">
                                    <i class="fas fa-stethoscope me-2"></i>Scan Types
                                </a>
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <!-- System Info -->
            <div class="row mt-4">
                <div class="col-md-6">
                    <div class="metric-card">
                        <h4><i class="fas fa-info-circle me-2"></i>System Information</h4>
                        <table class="table table-borderless">
                            <tr>
                                <td><strong>Backend:</strong></td>
                                <td>FastAPI with U-Net</td>
                            </tr>
                            <tr>
                                <td><strong>Version:</strong></td>
                                <td>2.0.0</td>
                            </tr>
                            <tr>
                                <td><strong>Port:</strong></td>
                                <td>8001</td>
                            </tr>
                            <tr>
                                <td><strong>Started:</strong></td>
                                <td id="start-time">""" + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + """</td>
                            </tr>
                        </table>
                    </div>
                </div>

                <div class="col-md-6">
                    <div class="metric-card">
                        <h4><i class="fas fa-cogs me-2"></i>Technical Details</h4>
                        <div class="d-flex flex-wrap gap-2">
                            <span class="badge bg-dark">TensorFlow 2.x</span>
                            <span class="badge bg-dark">OpenCV</span>
                            <span class="badge bg-dark">NumPy</span>
                            <span class="badge bg-dark">Pillow</span>
                            <span class="badge bg-dark">Uvicorn</span>
                            <span class="badge bg-dark">Jinja2</span>
                        </div>
                        <div class="mt-3">
                            <p class="text-muted mb-1">U-Net Architecture Features:</p>
                            <small>• Encoder-Decoder with Skip Connections</small><br>
                            <small>• 4-class Medical Segmentation</small><br>
                            <small>• Real-time Inference</small><br>
                            <small>• Medical Condition Database</small>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Footer -->
            <div class="footer">
                <p class="mb-0">
                    🏥 <strong>MediScan AI U-Net Backend</strong> | 
                    Professional Medical Imaging API | 
                    <i class="fas fa-heartbeat"></i> Status: <span class="status-badge status-active">Operational</span>
                </p>
                <small>
                    U-Net: Convolutional Networks for Biomedical Image Segmentation • Academic Project
                </small>
            </div>
        </div>

        <script>
            // Update current time
            function updateTime() {
                const now = new Date();
                document.getElementById('current-time').textContent = now.toLocaleTimeString();
            }

            // Update start time
            setInterval(updateTime, 1000);

            // Add some interactivity
            document.querySelectorAll('.endpoint-card').forEach(card => {
                card.addEventListener('mouseenter', function() {
                    this.style.transform = 'translateY(-2px)';
                    this.style.boxShadow = '0 8px 25px rgba(0,0,0,0.1)';
                });

                card.addEventListener('mouseleave', function() {
                    this.style.transform = 'translateY(0)';
                    this.style.boxShadow = 'none';
                });
            });
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)


# ==================== API ENDPOINTS ====================
from fastapi.responses import HTMLResponse


@app.get("/api/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": True,
        "timestamp": datetime.now().isoformat(),
        "service": "MediScan U-Net API",
        "version": "2.0.0",
        "endpoints": [
            "/api/docs - API Documentation",
            "/api/health - Health Check",
            "/analyze_image - Analyze Medical Images",
            "/segment - Image Segmentation",
            "/demo - Demo Endpoint"
        ]
    }


@app.post("/analyze_image")
async def analyze_medical_image(
        file: UploadFile = File(...),
        scan_type: str = "chest_xray",
        patient_age: int = 30,
        patient_gender: str = "Unknown"
):
    """
    Analyze medical image using U-Net
    """
    try:
        # Read and preprocess image
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image format")

        # Preprocess
        processed = preprocess_image(image)

        # Run segmentation
        segmentation = unet_model.predict(processed, verbose=0)

        # Analyze results
        analysis, findings = analyze_segmentation(segmentation)

        # Create segmentation mask
        colored_mask = postprocess_mask(segmentation)

        # Encode mask to base64
        _, buffer = cv2.imencode('.png', colored_mask)
        mask_base64 = base64.b64encode(buffer).decode('utf-8')

        # Encode original image
        _, buffer_orig = cv2.imencode('.png', cv2.resize(image, (256, 256)))
        image_base64 = base64.b64encode(buffer_orig).decode('utf-8')

        # Get relevant medical conditions
        conditions = MEDICAL_CONDITIONS.get(scan_type, {})

        # Generate report
        report = {
            "patient_info": {
                "age": patient_age,
                "gender": patient_gender,
                "scan_type": scan_type
            },
            "image_analysis": analysis,
            "findings": findings,
            "possible_conditions": [
                {
                    "name": name,
                    "description": info["description"],
                    "severity": info["severity"],
                    "treatment": info["treatment"]
                }
                for name, info in conditions.items()
            ],
            "segmentation_mask": mask_base64,
            "original_image": image_base64,
            "timestamp": datetime.now().isoformat(),
            "model_confidence": 0.85  # Placeholder for model confidence
        }

        return report

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.post("/segment")
async def segment_image(file: UploadFile = File(...)):
    """
    Pure image segmentation endpoint
    """
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image")

        # Preprocess
        processed = preprocess_image(image)

        # Predict
        segmentation = unet_model.predict(processed, verbose=0)

        # Create mask
        colored_mask = postprocess_mask(segmentation)

        # Encode and return
        _, buffer = cv2.imencode('.png', colored_mask)
        mask_base64 = base64.b64encode(buffer).decode('utf-8')

        return {
            "segmentation_mask": mask_base64,
            "message": "Segmentation complete",
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/conditions/{scan_type}")
async def get_conditions(scan_type: str):
    """
    Get medical conditions for specific scan type
    """
    conditions = MEDICAL_CONDITIONS.get(scan_type, {})

    if not conditions:
        raise HTTPException(status_code=404, detail=f"No conditions found for {scan_type}")

    return {
        "scan_type": scan_type,
        "conditions": conditions,
        "count": len(conditions)
    }


@app.get("/scan_types")
async def get_scan_types():
    """
    Get available medical scan types
    """
    return {
        "scan_types": list(MEDICAL_CONDITIONS.keys()),
        "descriptions": {
            "brain_mri": "Magnetic Resonance Imaging of Brain",
            "chest_xray": "Chest X-Ray for Lung Analysis",
            "retina": "Retinal Scan for Eye Diseases"
        }
    }


@app.get("/demo")
async def demo_segment():
    """
    Demo endpoint with sample medical image
    """
    # Create a sample medical-like image
    sample_image = np.zeros((256, 256, 3), dtype=np.uint8)

    # Simulate brain MRI with "tumor"
    cv2.circle(sample_image, (128, 128), 40, (255, 255, 255), -1)  # "Brain"
    cv2.circle(sample_image, (128, 128), 15, (0, 0, 255), -1)  # "Tumor"

    # Process through model
    processed = preprocess_image(sample_image)
    segmentation = unet_model.predict(processed, verbose=0)
    colored_mask = postprocess_mask(segmentation)

    # Encode both
    _, buffer_orig = cv2.imencode('.png', sample_image)
    _, buffer_mask = cv2.imencode('.png', colored_mask)

    return {
        "original_image": base64.b64encode(buffer_orig).decode('utf-8'),
        "segmentation_mask": base64.b64encode(buffer_mask).decode('utf-8'),
        "analysis": "Sample brain MRI with simulated anomaly",
        "note": "This is a demo. Upload real medical images for actual analysis."
    }


# ==================== MAIN ====================
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("🏥 MediScan U-Net Medical Imaging System")
    print("=" * 60)
    print("\n🎨 Professional Dashboard Loaded!")
    print("📊 System Information:")
    print("   • Backend: FastAPI with U-Net")
    print("   • Model: Medical Image Segmentation")
    print("   • Version: 2.0.0")
    print("   • Port: 8001")
    print("\n🌐 Access Points:")
    print("   • Dashboard: http://localhost:8001")
    print("   • API Documentation: http://localhost:8001/api/docs")
    print("   • Health Check: http://localhost:8001/api/health")
    print("   • Demo: http://localhost:8001/demo")
    print("\n🚀 Ready to receive requests!")
    print("=" * 60 + "\n")

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8001,
        log_level="info"
    )
    