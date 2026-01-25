"""
🧠 Train U-Net for Medical Image Segmentation
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import *
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import json

print("🧠 Starting U-Net Training for Medical Image Segmentation")


# Create synthetic medical data for training (for demo)
def create_synthetic_medical_data(num_samples=1000, img_size=256):
    """
    Create synthetic medical images and masks for training
    In real scenario, use real medical datasets like:
    - BraTS (Brain Tumors)
    - LUNA (Lung Nodules)
    - ISIC (Skin Lesions)
    - Chest X-Ray datasets
    """
    print(f"Creating {num_samples} synthetic medical images...")

    images = []
    masks = []

    for i in range(num_samples):
        # Create random "organ" shapes
        img = np.zeros((img_size, img_size, 3), dtype=np.float32)
        mask = np.zeros((img_size, img_size, 4), dtype=np.float32)  # 4 classes

        # Add background (class 0)
        mask[:, :, 0] = 1.0

        # Add "organ" (class 2) - circular/oval shapes
        center_x = np.random.randint(50, img_size - 50)
        center_y = np.random.randint(50, img_size - 50)
        radius = np.random.randint(30, 80)
        cv2.circle(img, (center_x, center_y), radius, (0.7, 0.7, 0.7), -1)
        cv2.circle(mask[:, :, 2], (center_x, center_y), radius, 1.0, -1)
        mask[:, :, 0] = np.where(mask[:, :, 2] > 0, 0, 1)  # Remove background where organ exists

        # Randomly add "anomaly" (class 1) - smaller circles
        if np.random.random() > 0.3:  # 70% chance of anomaly
            anomaly_radius = np.random.randint(5, 20)
            offset_x = np.random.randint(-40, 40)
            offset_y = np.random.randint(-40, 40)
            cv2.circle(img, (center_x + offset_x, center_y + offset_y),
                       anomaly_radius, (1.0, 0.0, 0.0), -1)
            cv2.circle(mask[:, :, 1], (center_x + offset_x, center_y + offset_y),
                       anomaly_radius, 1.0, -1)
            # Update other masks
            mask[:, :, 2] = np.where(mask[:, :, 1] > 0, 0, mask[:, :, 2])
            mask[:, :, 0] = np.where(mask[:, :, 1] > 0, 0, mask[:, :, 0])

        # Add "vessels" (class 3) - lines
        if np.random.random() > 0.5:
            num_vessels = np.random.randint(1, 3)
            for _ in range(num_vessels):
                pt1 = (np.random.randint(0, img_size), np.random.randint(0, img_size))
                pt2 = (np.random.randint(0, img_size), np.random.randint(0, img_size))
                thickness = np.random.randint(1, 3)
                cv2.line(img, pt1, pt2, (0.0, 0.0, 1.0), thickness)
                cv2.line(mask[:, :, 3], pt1, pt2, 1.0, thickness)

        # Add noise to simulate medical imaging artifacts
        noise = np.random.normal(0, 0.05, img.shape)
        img = np.clip(img + noise, 0, 1)

        images.append(img)
        masks.append(mask)

    return np.array(images), np.array(masks)


# Build U-Net model (same as backend)
def build_unet_model(input_shape=(256, 256, 3)):
    """Build U-Net model for medical image segmentation"""
    inputs = Input(input_shape)

    # Encoder
    c1 = Conv2D(64, 3, activation='relu', padding='same')(inputs)
    c1 = Conv2D(64, 3, activation='relu', padding='same')(c1)
    p1 = MaxPooling2D((2, 2))(c1)

    c2 = Conv2D(128, 3, activation='relu', padding='same')(p1)
    c2 = Conv2D(128, 3, activation='relu', padding='same')(c2)
    p2 = MaxPooling2D((2, 2))(c2)

    c3 = Conv2D(256, 3, activation='relu', padding='same')(p2)
    c3 = Conv2D(256, 3, activation='relu', padding='same')(c3)
    p3 = MaxPooling2D((2, 2))(c3)

    c4 = Conv2D(512, 3, activation='relu', padding='same')(p3)
    c4 = Conv2D(512, 3, activation='relu', padding='same')(c4)
    d4 = Dropout(0.5)(c4)
    p4 = MaxPooling2D((2, 2))(d4)

    # Bottleneck
    c5 = Conv2D(1024, 3, activation='relu', padding='same')(p4)
    c5 = Conv2D(1024, 3, activation='relu', padding='same')(c5)
    d5 = Dropout(0.5)(c5)

    # Decoder
    u6 = Conv2DTranspose(512, 2, strides=(2, 2), padding='same')(d5)
    u6 = concatenate([u6, d4])
    c6 = Conv2D(512, 3, activation='relu', padding='same')(u6)
    c6 = Conv2D(512, 3, activation='relu', padding='same')(c6)

    u7 = Conv2DTranspose(256, 2, strides=(2, 2), padding='same')(c6)
    u7 = concatenate([u7, c3])
    c7 = Conv2D(256, 3, activation='relu', padding='same')(u7)
    c7 = Conv2D(256, 3, activation='relu', padding='same')(c7)

    u8 = Conv2DTranspose(128, 2, strides=(2, 2), padding='same')(c7)
    u8 = concatenate([u8, c2])
    c8 = Conv2D(128, 3, activation='relu', padding='same')(u8)
    c8 = Conv2D(128, 3, activation='relu', padding='same')(c8)

    u9 = Conv2DTranspose(64, 2, strides=(2, 2), padding='same')(c8)
    u9 = concatenate([u9, c1])
    c9 = Conv2D(64, 3, activation='relu', padding='same')(u9)
    c9 = Conv2D(64, 3, activation='relu', padding='same')(c9)

    # Output layer
    outputs = Conv2D(4, 1, activation='softmax')(c9)

    model = Model(inputs=inputs, outputs=outputs, name='Medical_UNet')

    return model


# Training function
def train_unet():
    """Train U-Net model"""
    print("=" * 60)
    print("🧠 U-Net Medical Image Segmentation Training")
    print("=" * 60)

    # Parameters
    IMG_SIZE = 256
    BATCH_SIZE = 8
    EPOCHS = 50
    NUM_SAMPLES = 1000  # Increase for better results

    # Create synthetic data
    print("\n📊 Creating training data...")
    X, y = create_synthetic_medical_data(NUM_SAMPLES, IMG_SIZE)

    # Split data
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")

    # Build model
    print("\n🏗️ Building U-Net model...")
    model = build_unet_model((IMG_SIZE, IMG_SIZE, 3))

    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss='categorical_crossentropy',
        metrics=[
            'accuracy',
            keras.metrics.Precision(name='precision'),
            keras.metrics.Recall(name='recall'),
            keras.metrics.MeanIoU(num_classes=4, name='mean_iou')
        ]
    )

    model.summary()

    # Callbacks
    callbacks = [
        ModelCheckpoint(
            'models/unet_best.h5',
            monitor='val_mean_iou',
            mode='max',
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6
        )
    ]

    # Data augmentation
    datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        vertical_flip=True,
        fill_mode='nearest'
    )

    # Train
    print("\n🚀 Starting training...")
    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        steps_per_epoch=len(X_train) // BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1
    )

    # Save final model
    model.save('models/unet_final.h5')
    print("✅ Model saved as 'models/unet_final.h5'")

    # Save training history
    with open('models/training_history.json', 'w') as f:
        json.dump(history.history, f)

    # Plot results
    plot_training_results(history)

    return model, history


def plot_training_results(history):
    """Plot training metrics"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Loss
    axes[0, 0].plot(history.history['loss'], label='Train Loss')
    axes[0, 0].plot(history.history['val_loss'], label='Val Loss')
    axes[0, 0].set_title('Loss')
    axes[0, 0].legend()

    # Accuracy
    axes[0, 1].plot(history.history['accuracy'], label='Train Acc')
    axes[0, 1].plot(history.history['val_accuracy'], label='Val Acc')
    axes[0, 1].set_title('Accuracy')
    axes[0, 1].legend()

    # Mean IoU
    axes[1, 0].plot(history.history['mean_iou'], label='Train mIoU')
    axes[1, 0].plot(history.history['val_mean_iou'], label='Val mIoU')
    axes[1, 0].set_title('Mean IoU')
    axes[1, 0].legend()

    # Learning Rate
    if 'lr' in history.history:
        axes[1, 1].plot(history.history['lr'])
        axes[1, 1].set_title('Learning Rate')
        axes[1, 1].set_yscale('log')

    plt.tight_layout()
    plt.savefig('models/training_plot.png', dpi=300)
    plt.show()


def test_model(model):
    """Test the trained model"""
    print("\n🧪 Testing model...")

    # Create test data
    X_test, y_test = create_synthetic_medical_data(10, 256)

    # Predict
    predictions = model.predict(X_test)

    # Visualize results
    fig, axes = plt.subplots(3, 4, figsize=(15, 10))

    for i in range(3):
        # Original image
        axes[i, 0].imshow(X_test[i])
        axes[i, 0].set_title(f"Original {i + 1}")
        axes[i, 0].axis('off')

        # Ground truth mask (class 1 - anomaly)
        gt_mask = np.argmax(y_test[i], axis=-1)
        axes[i, 1].imshow(gt_mask, cmap='viridis')
        axes[i, 1].set_title(f"Ground Truth {i + 1}")
        axes[i, 1].axis('off')

        # Predicted mask
        pred_mask = np.argmax(predictions[i], axis=-1)
        axes[i, 2].imshow(pred_mask, cmap='viridis')
        axes[i, 2].set_title(f"Predicted {i + 1}")
        axes[i, 2].axis('off')

        # Overlay
        overlay = X_test[i].copy()
        anomaly_mask = (pred_mask == 1)
        overlay[anomaly_mask] = [1, 0, 0]  # Red for anomalies
        axes[i, 3].imshow(overlay)
        axes[i, 3].set_title(f"Overlay {i + 1}")
        axes[i, 3].axis('off')

    plt.tight_layout()
    plt.savefig('models/test_results.png', dpi=300)
    plt.show()

    print("✅ Testing complete!")


if __name__ == "__main__":
    # Create directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('data', exist_ok=True)

    # Train model
    model, history = train_unet()

    # Test model
    test_model(model)

    print("\n" + "=" * 60)
    print("🎉 U-Net Training Complete!")
    print("=" * 60)
    print(f"\n📁 Files created:")
    print("  - models/unet_best.h5 (Best model)")
    print("  - models/unet_final.h5 (Final model)")
    print("  - models/training_history.json")
    print("  - models/training_plot.png")
    print("  - models/test_results.png")

    print("\n🚀 Use 'backend_dashboard.py' to run the U-Net API")
    IMAGE_DIR = "dataset/images"
    MASK_DIR = "dataset/masks"
