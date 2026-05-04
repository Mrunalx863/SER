# train_ser.py
# Speech Emotion Recognition — LSTM Model Training
# Dataset: TESS (Toronto Emotional Speech Set)
# Place dataset in: data/TESS Toronto emotional speech set data/
#
# Run: python train_ser.py

import os
import numpy as np
import pandas as pd
import librosa
import joblib
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from keras.models import Sequential
from keras.layers import Dense, LSTM, Dropout, BatchNormalization
from keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from keras.optimizers import Adam
import tensorflow as tf
import warnings
warnings.filterwarnings('ignore')

os.makedirs("models", exist_ok=True)
np.random.seed(42)
tf.random.set_seed(42)

# ── Emotion label mapping ─────────────────────────────────────────────────────
EMOTION_LABELS = {
    0: 'Angry',
    1: 'Disgust',
    2: 'Fear',
    3: 'Happy',
    4: 'Neutral',
    5: 'Sad',
    6: 'Surprise'
}

# ── Load Dataset ──────────────────────────────────────────────────────────────
print("Loading TESS dataset (folder-based)...")
paths = []
labels = []

DATASET_PATH = "data/TESS"

for root, dirs, files in os.walk(DATASET_PATH):
    for file in files:
        if file.endswith(".wav"):
            full_path = os.path.join(root, file)
            paths.append(full_path)

            # 👉 Extract label from folder name
            folder_name = os.path.basename(root).lower()

            # Example: OAF_angry → angry
            label = folder_name.split("_")[-1]

            # Fix naming differences
            if label in ["pleasant", "pleasant_surprise", "pleasant_surprised", "surprised"]:
             label = "surprise"

            labels.append(label)

df = pd.DataFrame({'speech': paths, 'label': labels})
print(f"Dataset loaded: {len(df)} samples")
print(f"Class distribution:\n{df['label'].value_counts()}")


# ── Audio Augmentation ────────────────────────────────────────────────────────
def augment_audio(data, sr):
    """Apply random augmentation: time stretch, noise injection, time shift."""
    if np.random.random() < 0.5:
        rate = np.random.uniform(0.8, 1.2)
        data = librosa.effects.time_stretch(data, rate=rate)

    if np.random.random() < 0.5:
        noise = np.random.randn(len(data))
        data = data + 0.005 * noise

    if np.random.random() < 0.5:
        shift = np.random.randint(-sr // 10, sr // 10)
        data = np.roll(data, shift)
        if shift > 0:
            data[:shift] = 0
        else:
            data[shift:] = 0
    return data


# ── MFCC Feature Extraction ───────────────────────────────────────────────────
def extract_mfcc(filename, augment=False):
    """Load audio, optionally augment, and extract 40 MFCC coefficients."""
    y, sr = librosa.load(filename, duration=3, offset=0.5)
    if augment:
        y = augment_audio(y, sr)
        if y.ndim != 1:
            raise ValueError("Augmented audio is not 1D.")
    mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
    return mfcc


# ── Extract Features ──────────────────────────────────────────────────────────
print("\nExtracting MFCC features (original)...")
X_original  = np.array([extract_mfcc(p, augment=False) for p in df['speech']])

print("Extracting MFCC features (augmented)...")
X_augmented = np.array([extract_mfcc(p, augment=True)  for p in df['speech']])

# Combine original + augmented
X_combined = np.vstack([X_original, X_augmented])          # (5600, 40)
X = np.expand_dims(X_combined, -1)                          # (5600, 40, 1)

y_labels_combined = np.concatenate([df['label'].values, df['label'].values])

# ── Encode Labels ─────────────────────────────────────────────────────────────
enc = OneHotEncoder(sparse_output=False)
y = enc.fit_transform(y_labels_combined.reshape(-1, 1))     # (5600, 7)
joblib.dump(enc, "models/ser_encoder.pkl")
print(f"Feature shape: {X.shape} | Label shape: {y.shape}")

# ── Train / Val Split ─────────────────────────────────────────────────────────
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=np.argmax(y, axis=1)
)
print(f"Train: {len(X_train)} | Val: {len(X_val)}")

# ── Build LSTM Model ──────────────────────────────────────────────────────────
model = Sequential([
    LSTM(256, return_sequences=False, input_shape=(40, 1)),
    BatchNormalization(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dropout(0.1),
    Dense(7, activation='softmax')
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

# ── Callbacks ─────────────────────────────────────────────────────────────────
callbacks = [
    ModelCheckpoint(
        filepath='models/ser_model.keras',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    ),
    EarlyStopping(
        monitor='val_accuracy',
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.3,
        patience=4,
        min_lr=1e-6,
        verbose=1
    )
]

# ── Train ─────────────────────────────────────────────────────────────────────
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=64,
    callbacks=callbacks,
    verbose=1
)

# ── Evaluate ──────────────────────────────────────────────────────────────────
y_pred = np.argmax(model.predict(X_val, verbose=0), axis=1)
y_true = np.argmax(y_val, axis=1)
label_names = [EMOTION_LABELS[i] for i in range(7)]

print("\n── Classification Report ────────────────────────")
print(classification_report(y_true, y_pred, target_names=label_names, zero_division=0))
print("── Confusion Matrix ─────────────────────────────")
print(confusion_matrix(y_true, y_pred))

val_acc = np.mean(y_pred == y_true)
print(f"\nFinal Validation Accuracy: {val_acc:.4f} ({val_acc*100:.2f}%)")
print("SER Model saved → models/ser_model.keras")