import os
import numpy as np
import cv2
import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd

print("--- Script Started Successfully ---")

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# =========================
# PARAMETERS
# =========================
IMG_SIZE = 160
BATCH_SIZE = 2
EPOCHS = 15

BASE_DIR = r"D:\Capstone_lung_segmentation\Capstone_lung_segmentation\Normalized Data\covidqu\Lung Segmentation Data"

TRAIN_DIR = os.path.join(BASE_DIR, "Train", "Normal")
VAL_DIR   = os.path.join(BASE_DIR, "Val", "Normal")

JSRT_IMG_DIR  = r"D:\Capstone_lung_segmentation\Capstone_lung_segmentation\Normalized Data\jsrt\cxr"
JSRT_MASK_DIR = r"D:\Capstone_lung_segmentation\Capstone_lung_segmentation\Normalized Data\jsrt\masks"

SYNTH_IMG_DIR = r"D:\Capstone_lung_segmentation\Capstone_lung_segmentation\Normalized Data\synth\cxr"

# OUTPUT FOLDERS
OUTPUT_JSRT   = r"D:\Capstone_lung_segmentation\Capstone_lung_segmentation\outputs_jsrt"
OUTPUT_SYNTH  = r"D:\Capstone_lung_segmentation\Capstone_lung_segmentation\outputs_synth"
OUTPUT_EVAL   = r"D:\Capstone_lung_segmentation\Capstone_lung_segmentation\evaluation_results"

os.makedirs(OUTPUT_JSRT, exist_ok=True)
os.makedirs(OUTPUT_SYNTH, exist_ok=True)
os.makedirs(OUTPUT_EVAL, exist_ok=True)

# =========================
# PREPROCESSING
# =========================
def preprocess_image(path):
    img = cv2.imread(path, 0)

    clahe = cv2.createCLAHE(2.0, (8,8))
    img = clahe.apply(img)

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.stack([img, img, img], axis=-1)

    return img

def preprocess_mask(path):
    mask = cv2.imread(path, 0)
    mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))
    mask = (mask > 127).astype(np.float32)
    mask = np.expand_dims(mask, axis=-1)
    return mask

# =========================
# LOAD DATA
# =========================
def load_data(folder):
    img_dir = os.path.join(folder, "images")
    mask_dir = os.path.join(folder, "lung masks")

    imgs, masks = [], []

    img_files = sorted([f for f in os.listdir(img_dir) if f.endswith(('.png','.jpg'))])
    mask_files = sorted([f for f in os.listdir(mask_dir) if f.endswith(('.png','.jpg'))])

    for i, (img_f, mask_f) in enumerate(zip(img_files, mask_files)):
        try:
            imgs.append(preprocess_image(os.path.join(img_dir, img_f)))
            masks.append(preprocess_mask(os.path.join(mask_dir, mask_f)))
            if i % 50 == 0:
                print(f"--- Processed {i} images in {folder} ---")
        except Exception as e:
            print(f"Error processing {img_f}: {e}")
            continue

    return np.array(imgs), np.array(masks)

# =========================
# MODEL
# =========================
def build_model():
    base = MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights='imagenet')
    base.trainable = False

    skips = [
        base.get_layer("block_1_expand_relu").output,
        base.get_layer("block_3_expand_relu").output,
        base.get_layer("block_6_expand_relu").output,
        base.get_layer("block_13_expand_relu").output,
    ]

    x = base.get_layer("block_16_project").output

    for skip in reversed(skips):
        x = layers.Conv2DTranspose(256, 3, strides=2, padding='same')(x)
        x = layers.Concatenate()([x, skip])
        x = layers.Conv2D(256, 3, activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)

    x = layers.Conv2DTranspose(128, 3, strides=2, padding='same')(x)
    output = layers.Conv2D(1, 1, activation='sigmoid')(x)

    return models.Model(inputs=base.input, outputs=output)

# =========================
# LOSS
# =========================
def dice_loss(y_true, y_pred):
    smooth = 1e-6
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return 1 - (2.*intersection + smooth) / (
        tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth
    )

def combined_loss(y_true, y_pred):
    return tf.keras.losses.binary_crossentropy(y_true, y_pred) + dice_loss(y_true, y_pred)

# =========================
# METRICS
# =========================
def dice_coef(y_true, y_pred):
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    return (2*np.sum(y_true*y_pred)+1e-6)/(np.sum(y_true)+np.sum(y_pred)+1e-6)

def iou(y_true, y_pred):
    inter = np.sum(y_true*y_pred)
    union = np.sum(y_true)+np.sum(y_pred)-inter
    return (inter+1e-6)/(union+1e-6)

# =========================
# LOAD DATA
# =========================
print("Loading data...")

X_train, y_train = load_data(TRAIN_DIR)
print(f"X_train shape: {X_train.shape if len(X_train) > 0 else 'EMPTY'}")
print(f"y_train shape: {y_train.shape if len(y_train) > 0 else 'EMPTY'}")

if len(X_train) == 0:
    print("No training data loaded! Exiting.")
    exit(1)

X_val, y_val = load_data(VAL_DIR)
print(f"X_val shape: {X_val.shape if len(X_val) > 0 else 'EMPTY'}")

# =========================
# TRAIN
# =========================
model = build_model()
model.compile(optimizer=Adam(1e-4), loss=combined_loss)

early_stop = EarlyStopping(
    patience=3,
    restore_best_weights=True
)

model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=1,
    callbacks=[early_stop]
)

# SAVE MODEL
model.save(os.path.join(OUTPUT_EVAL, "lung_model.h5"))

# =========================
# TEST: JSRT
# =========================
print("Testing on JSRT...")

dice_scores = []
iou_scores = []
results = []

jsrt_imgs = sorted(os.listdir(JSRT_IMG_DIR))
jsrt_masks = sorted(os.listdir(JSRT_MASK_DIR))

for i, (img_f, mask_f) in enumerate(zip(jsrt_imgs, jsrt_masks)):

    img = preprocess_image(os.path.join(JSRT_IMG_DIR, img_f))
    gt  = preprocess_mask(os.path.join(JSRT_MASK_DIR, mask_f))

    pred = model.predict(np.expand_dims(img,0))[0]
    pred = (pred > 0.5).astype(np.uint8)

    kernel = np.ones((5,5), np.uint8)
    pred = cv2.morphologyEx(pred, cv2.MORPH_CLOSE, kernel)
    pred = cv2.morphologyEx(pred, cv2.MORPH_OPEN, kernel)

    d = dice_coef(gt, pred)
    j = iou(gt, pred)

    dice_scores.append(d)
    iou_scores.append(j)

    results.append([img_f, d, j])

    # SAVE IMAGE OUTPUT
    plt.figure(figsize=(10,3))

    plt.subplot(1,3,1)
    plt.title("Original")
    plt.imshow(img[:,:,0], cmap='gray')
    plt.axis('off')

    plt.subplot(1,3,2)
    plt.title("Ground Truth")
    plt.imshow(gt.squeeze(), cmap='gray')
    plt.axis('off')

    plt.subplot(1,3,3)
    plt.title(f"Pred\nD:{d:.3f} IoU:{j:.3f}")
    plt.imshow(pred.squeeze(), cmap='gray')
    plt.axis('off')

    plt.savefig(os.path.join(OUTPUT_JSRT, f"jsrt_{i}.png"), bbox_inches='tight')
    plt.close()

# =========================
# SAVE METRICS
# =========================
df = pd.DataFrame(results, columns=["Image", "Dice", "IoU"])
df.to_csv(os.path.join(OUTPUT_EVAL, "jsrt_metrics.csv"), index=False)

print("\n===== FINAL RESULTS =====")
print("Mean Dice:", np.mean(dice_scores))
print("Mean IoU :", np.mean(iou_scores))

# =========================
# TEST: SYNTH
# =========================
print("\nTesting on Synthetic...")

synth_imgs = sorted(os.listdir(SYNTH_IMG_DIR))

for i, img_f in enumerate(synth_imgs):

    img = preprocess_image(os.path.join(SYNTH_IMG_DIR, img_f))
    pred = model.predict(np.expand_dims(img,0))[0]
    pred = (pred > 0.5).astype(np.uint8)

    kernel = np.ones((5,5), np.uint8)
    pred = cv2.morphologyEx(pred, cv2.MORPH_CLOSE, kernel)
    pred = cv2.morphologyEx(pred, cv2.MORPH_OPEN, kernel)

    plt.figure(figsize=(8,3))

    plt.subplot(1,2,1)
    plt.title("Original")
    plt.imshow(img[:,:,0], cmap='gray')
    plt.axis('off')

    plt.subplot(1,2,2)
    plt.title("Prediction")
    plt.imshow(pred.squeeze(), cmap='gray')
    plt.axis('off')

    plt.savefig(os.path.join(OUTPUT_SYNTH, f"synth_{i}.png"), bbox_inches='tight')
    plt.close()

print("All outputs saved!")