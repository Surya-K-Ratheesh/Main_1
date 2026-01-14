import numpy as np
from pathlib import Path
import sys
import json
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers, callbacks

# #region agent log
LOG_PATH = r"C:\Users\Asus\Desktop\CODE\MAIN_4\.cursor\debug.log"
def log_debug(hypothesis_id, location, message, data):
    try:
        with open(LOG_PATH, 'a', encoding='utf-8') as f:
            f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":hypothesis_id,"location":location,"message":message,"data":data,"timestamp":__import__('time').time()*1000})+"\n")
    except: pass
# #endregion

# Load your CLAHE-processed images
OUTPUT_ROOT = Path(r"C:/Users/Asus/Desktop/CODE/MAIN_4/data/CT_KIDNEY_TUMOR_CLAHE")
X, y = [], []
for i, cls_name in enumerate(["Normal", "Tumor"]):
    cls_dir = OUTPUT_ROOT / cls_name
    print(f"Loading {cls_name}: {len(list(cls_dir.glob('*_clahe.npy')))} images")
    for npy_file in cls_dir.glob("*_clahe.npy"):
        img = np.load(npy_file)  # Loads (224,224,3) float32 instantly
        X.append(img)
        y.append(i)

X = np.array(X)
y = np.array(y)
# #region agent log
log_debug("B", "train.py:33", "Before print without emoji", {"stdout_encoding": sys.stdout.encoding, "default_encoding": sys.getdefaultencoding(), "X_shape": str(X.shape)})
# #endregion
print(f"Dataset ready: {X.shape} images, classes: {np.bincount(y)}")
# #region agent log
log_debug("A", "train.py:36", "After print without emoji", {"success": True})
# #endregion

# Train/test split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Class weights (fixes Normal bias)
class_weights = compute_class_weight('balanced', classes=[0,1], y=y_train)
class_weight_dict = {0: class_weights[0], 1: class_weights[1]}
print(f"Class weights: {class_weight_dict}")

# EfficientNetB0 (SOTA for medical imaging)
base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224,224,3))
base_model.trainable = False

model = tf.keras.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.4),
    layers.Dense(1, activation='sigmoid')  # Tumor probability
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy', 'auc'])

# Train
early_stop = callbacks.EarlyStopping(monitor='val_auc', patience=5, restore_best_weights=True)
history = model.fit(X_train, y_train, epochs=20, batch_size=32, 
                    validation_data=(X_val, y_val),
                    class_weight=class_weight_dict,
                    callbacks=[early_stop])

model.save("kidney_tumor_detector.h5")
print("Model saved!")
