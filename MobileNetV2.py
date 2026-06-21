import os
import numpy as np
import cv2
import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd
from scipy.ndimage import distance_transform_edt
from skimage import morphology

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

# Updated BASE_DIR to match your folder structure
BASE_DIR = r"D:\Standard_Data\Standard_Data"

TRAIN_DIR = os.path.join(BASE_DIR, "train")
VAL_DIR = os.path.join(BASE_DIR, "val")
TEST_DIR = os.path.join(BASE_DIR, "test")
SYNTH_DIR = os.path.join(BASE_DIR, "synth")

OUTPUT_DIR = r"D:\Standard_Data\Segmented_Outputs_MobileNetV2"

# OUTPUT FOLDERS
OUTPUT_TEST = os.path.join(OUTPUT_DIR, "outputs_test")
OUTPUT_SYNTH = os.path.join(OUTPUT_DIR, "outputs_synth")
OUTPUT_EVAL = os.path.join(OUTPUT_DIR, "evaluation_results")

os.makedirs(OUTPUT_TEST, exist_ok=True)
os.makedirs(OUTPUT_SYNTH, exist_ok=True)
os.makedirs(OUTPUT_EVAL, exist_ok=True)

# =========================
# PREPROCESSING
# =========================
def preprocess_image(path):
    img = cv2.imread(path, 0)
    if img is None:
        raise ValueError(f"Could not read image: {path}")

    clahe = cv2.createCLAHE(2.0, (8,8))
    img = clahe.apply(img)

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.stack([img, img, img], axis=-1)

    return img

def preprocess_mask(path):
    mask = cv2.imread(path, 0)
    if mask is None:
        raise ValueError(f"Could not read mask: {path}")
    mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))
    mask = (mask > 127).astype(np.float32)
    mask = np.expand_dims(mask, axis=-1)
    return mask

# =========================
# LOAD DATA
# =========================
def load_data_with_subfolders(base_dir):
    """
    Load data from a directory containing one subfolder per disease class.
    Each class folder must contain a 'cxr' folder and a 'masks' folder,
    with matching filenames between the two.
    """
    imgs, masks = [], []

    if not os.path.exists(base_dir):
        print(f"Directory does not exist: {base_dir}")
        return np.array(imgs), np.array(masks)

    class_folders = [f for f in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, f))]
    print(f"\nFound classes in {os.path.basename(base_dir)}: {class_folders}")

    VALID_EXTS = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')

    for class_folder in class_folders:
        class_path = os.path.join(base_dir, class_folder)
        img_dir = os.path.join(class_path, "cxr")
        mask_dir = os.path.join(class_path, "masks")

        # Hard checks instead of silent guessing/fallback
        if not os.path.isdir(img_dir):
            print(f"  [{class_folder}] ERROR: 'cxr' folder not found at {img_dir}. "
                  f"Contents of class folder: {os.listdir(class_path)}")
            continue
        if not os.path.isdir(mask_dir):
            print(f"  [{class_folder}] ERROR: 'masks' folder not found at {mask_dir}. "
                  f"Contents of class folder: {os.listdir(class_path)}")
            continue

        img_files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(VALID_EXTS)])
        mask_files = sorted([f for f in os.listdir(mask_dir) if f.lower().endswith(VALID_EXTS)])

        print(f"  [{class_folder}] {len(img_files)} images, {len(mask_files)} masks")

        if len(img_files) == 0:
            print(f"  [{class_folder}] ERROR: cxr folder is empty: {img_dir}")
            continue
        if len(mask_files) == 0:
            print(f"  [{class_folder}] ERROR: masks folder is empty: {mask_dir}")
            continue

        # Build lookup by exact basename (filename without extension), case-insensitive
        mask_lookup = {os.path.splitext(mf)[0].lower(): mf for mf in mask_files}

        # Fallback lookup by trailing numeric ID (e.g. CXR_Images_240 <-> CXR_Mask_240)
        import re
        numeric_lookup = {}
        for mf in mask_files:
            m_base = os.path.splitext(mf)[0]
            digits = re.findall(r'\d+', m_base)
            if digits:
                numeric_lookup[digits[-1]] = mf

        matched_count = 0
        unmatched = []
        for img_f in img_files:
            base_name = os.path.splitext(img_f)[0].lower()
            matched_mask = mask_lookup.get(base_name)

            # Fallback: match by trailing number if exact basename match failed
            if not matched_mask:
                img_digits = re.findall(r'\d+', os.path.splitext(img_f)[0])
                if img_digits and img_digits[-1] in numeric_lookup:
                    matched_mask = numeric_lookup[img_digits[-1]]

            if matched_mask:
                try:
                    img_path = os.path.join(img_dir, img_f)
                    mask_path = os.path.join(mask_dir, matched_mask)
                    imgs.append(preprocess_image(img_path))
                    masks.append(preprocess_mask(mask_path))
                    matched_count += 1
                except Exception as e:
                    print(f"  [{class_folder}] Error processing pair ({img_f}, {matched_mask}): {e}")
            else:
                unmatched.append(img_f)

        print(f"  [{class_folder}] Successfully matched {matched_count}/{len(img_files)} pairs")
        if unmatched:
            print(f"  [{class_folder}] {len(unmatched)} unmatched images (no mask with same name), "
                  f"e.g.: {unmatched[:5]}")

    return np.array(imgs), np.array(masks)


def load_data_flat(folder):
    """Load data from a flat folder structure with various possible folder names"""
    possible_img_folders = ["cxr", "images", "image", "img", "CXR", "Images"]
    possible_mask_folders = ["masks", "mask", "lung masks", "lung_masks", "segmentation", "gt", "Masks"]

    VALID_EXTS = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')

    img_dir = None
    for folder_name in possible_img_folders:
        test_dir = os.path.join(folder, folder_name)
        if os.path.exists(test_dir) and os.path.isdir(test_dir):
            img_dir = test_dir
            break
            
    mask_dir = None
    for folder_name in possible_mask_folders:
        test_dir = os.path.join(folder, folder_name)
        if os.path.exists(test_dir) and os.path.isdir(test_dir):
            mask_dir = test_dir
            break

    if img_dir is None or mask_dir is None:
        # Fallback to current directory root if subdirectories don't exist
        img_dir, mask_dir = folder, folder

    imgs, masks = [], []
    img_files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(VALID_EXTS)])
    mask_files = sorted([f for f in os.listdir(mask_dir) if f.lower().endswith(VALID_EXTS)])

    if len(img_files) == 0 or len(mask_files) == 0:
        return np.array([]), np.array([])

    import re
    # Build dictionary lookup map
    mask_lookup = {}
    for mf in mask_files:
        m_base = os.path.splitext(mf)[0]
        mask_lookup[mf.lower()] = mf
        mask_lookup[m_base.lower()] = mf
        digits = re.findall(r'\d+', m_base)
        if digits:
            mask_lookup[f"num_{digits[-1]}"] = mf

    for img_f in img_files:
        base_name = os.path.splitext(img_f)[0]
        matched_mask = None
        
        if img_f.lower() in mask_lookup:
            matched_mask = mask_lookup[img_f.lower()]
        elif base_name.lower() in mask_lookup:
            matched_mask = mask_lookup[base_name.lower()]
        else:
            for suffix in ['_mask', '_seg', '_gt', '_groundtruth', '_label', 'mask']:
                clean_base = base_name.lower().replace(suffix, '')
                if clean_base in mask_lookup:
                    matched_mask = mask_lookup[clean_base]
                    break
                    
        if not matched_mask:
            img_digits = re.findall(r'\d+', base_name)
            if img_digits and f"num_{img_digits[-1]}" in mask_lookup:
                matched_mask = mask_lookup[f"num_{img_digits[-1]}"]

        if matched_mask:
            try:
                imgs.append(preprocess_image(os.path.join(img_dir, img_f)))
                masks.append(preprocess_mask(os.path.join(mask_dir, matched_mask)))
            except Exception as e:
                print(f"Error parsing pair {img_f}: {e}")
                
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
# METRIC FUNCTIONS
# =========================
def dice_score(gt, pred):
    gt = gt.flatten()
    pred = pred.flatten()
    intersection = float(np.sum(gt * pred))
    return (2.0 * intersection) / (float(np.sum(gt)) + float(np.sum(pred)) + 1e-8)

def jaccard_index(gt, pred):
    gt = gt.flatten()
    pred = pred.flatten()
    intersection = float(np.sum(gt * pred))
    union = float(np.sum(gt)) + float(np.sum(pred)) - intersection
    return intersection / (union + 1e-8)

def sensitivity(gt, pred):
    gt = gt.flatten()
    pred = pred.flatten()
    tp = float(np.sum(gt * pred))
    fn = float(np.sum(gt * (1 - pred)))
    return tp / (tp + fn + 1e-8)

def specificity(gt, pred):
    gt = gt.flatten()
    pred = pred.flatten()
    tn = float(np.sum((1 - gt) * (1 - pred)))
    fp = float(np.sum((1 - gt) * pred))
    return tn / (tn + fp + 1e-8)

def matthews_correlation_coefficient(gt, pred):
    gt = gt.flatten()
    pred = pred.flatten()
    tp = float(np.sum(gt * pred))
    tn = float(np.sum((1 - gt) * (1 - pred)))
    fp = float(np.sum((1 - gt) * pred))
    fn = float(np.sum(gt * (1 - pred)))
    numerator = (tp * tn) - (fp * fn)
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) + 1e-8
    return numerator / denominator

def cohens_kappa(gt, pred):
    gt = gt.flatten()
    pred = pred.flatten()
    tp = float(np.sum(gt * pred))
    tn = float(np.sum((1 - gt) * (1 - pred)))
    fp = float(np.sum((1 - gt) * pred))
    fn = float(np.sum(gt * (1 - pred)))
    n = tp + tn + fp + fn
    po = (tp + tn) / (n + 1e-8)
    p_gt_pos = (tp + fn) / (n + 1e-8)
    p_gt_neg = (tn + fp) / (n + 1e-8)
    p_pr_pos = (tp + fp) / (n + 1e-8)
    p_pr_neg = (tn + fn) / (n + 1e-8)
    pe = (p_gt_pos * p_pr_pos) + (p_gt_neg * p_pr_neg)
    return (po - pe) / (1.0 - pe + 1e-8)

def hausdorff95(gt, pred):
    gt = gt.squeeze().astype(bool)
    pred = pred.squeeze().astype(bool)
    gt_border = morphology.binary_dilation(gt) ^ gt
    pred_border = morphology.binary_dilation(pred) ^ pred
    if not gt_border.any() or not pred_border.any():
        return np.nan
    d_gt_to_pred = distance_transform_edt(~pred_border)[gt_border]
    d_pred_to_gt = distance_transform_edt(~gt_border)[pred_border]
    return float(np.percentile(np.hstack([d_gt_to_pred, d_pred_to_gt]), 95))

def normalized_surface_distance(gt, pred, delta=2.0):
    gt = gt.squeeze().astype(bool)
    pred = pred.squeeze().astype(bool)
    gt_border = morphology.binary_dilation(gt) ^ gt
    pred_border = morphology.binary_dilation(pred) ^ pred
    if not gt_border.any() or not pred_border.any():
        return np.nan
    d_gt_to_pred = distance_transform_edt(~pred_border)[gt_border]
    d_pred_to_gt = distance_transform_edt(~gt_border)[pred_border]
    gt_within = np.sum(d_gt_to_pred <= delta)
    pred_within = np.sum(d_pred_to_gt <= delta)
    return (gt_within + pred_within) / (len(d_gt_to_pred) + len(d_pred_to_gt) + 1e-8)

def compute_all_metrics(gt, pred):
    return {
        "DSC": dice_score(gt, pred),
        "IoU": jaccard_index(gt, pred),
        "Sens": sensitivity(gt, pred),
        "Spec": specificity(gt, pred),
        "MCC": matthews_correlation_coefficient(gt, pred),
        "Kappa": cohens_kappa(gt, pred),
        "HD95": hausdorff95(gt, pred),
        "NSD": normalized_surface_distance(gt, pred, delta=2.0),
    }

# =========================
# POST-PROCESSING
# =========================
def postprocess_prediction(pred):
    pred = (pred > 0.5).astype(np.uint8)
    kernel = np.ones((5,5), np.uint8)
    pred = cv2.morphologyEx(pred, cv2.MORPH_CLOSE, kernel)
    pred = cv2.morphologyEx(pred, cv2.MORPH_OPEN, kernel)
    return pred

# =========================
# LOAD DATA
# =========================
print("Loading data...")

# Try loading from subfolder structure first
X_train, y_train = load_data_with_subfolders(TRAIN_DIR)
if len(X_train) == 0:
    # Fall back to flat structure
    X_train, y_train = load_data_flat(TRAIN_DIR)

print(f"X_train shape: {X_train.shape if len(X_train) > 0 else 'EMPTY'}")
print(f"y_train shape: {y_train.shape if len(y_train) > 0 else 'EMPTY'}")

if len(X_train) == 0:
    print("No training data loaded! Exiting.")
    exit(1)

X_val, y_val = load_data_with_subfolders(VAL_DIR)
if len(X_val) == 0:
    X_val, y_val = load_data_flat(VAL_DIR)
print(f"X_val shape: {X_val.shape if len(X_val) > 0 else 'EMPTY'}")

# Load test data
X_test, y_test = load_data_with_subfolders(TEST_DIR)
if len(X_test) == 0:
    X_test, y_test = load_data_flat(TEST_DIR)
print(f"X_test shape: {X_test.shape if len(X_test) > 0 else 'EMPTY'}")
print(f"y_test shape: {y_test.shape if len(y_test) > 0 else 'EMPTY'}")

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
# TEST: Test Set - Generate Segmentations and Calculate Metrics
# =========================
print("\n" + "="*60)
print("TESTING ON TEST SET - Generating Segmentations")
print("="*60)

if len(X_test) > 0 and len(y_test) > 0:
    all_metrics = []
    results = []

    for i in range(len(X_test)):
        img = X_test[i]
        gt = y_test[i]
        
        # Generate segmentation prediction
        pred = model.predict(np.expand_dims(img, 0), verbose=0)[0]
        pred = postprocess_prediction(pred)
        
        # Calculate all metrics
        metrics = compute_all_metrics(gt, pred)
        metrics['Image'] = f"test_{i}"
        all_metrics.append(metrics)
        results.append([f"test_{i}"] + list(metrics.values()))
        
        # Save segmentation visualization
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 3, 1)
        plt.title("Original Image")
        plt.imshow(img[:,:,0], cmap='gray')
        plt.axis('off')
        
        plt.subplot(1, 3, 2)
        plt.title("Ground Truth Mask")
        plt.imshow(gt.squeeze(), cmap='gray')
        plt.axis('off')
        
        plt.subplot(1, 3, 3)
        plt.title(f"Predicted Mask\nDSC: {metrics['DSC']:.3f} | IoU: {metrics['IoU']:.3f}")
        plt.imshow(pred.squeeze(), cmap='gray')
        plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_TEST, f"test_segmentation_{i}.png"), dpi=150, bbox_inches='tight')
        plt.close()
        
        # Save just the prediction mask as a separate image
        cv2.imwrite(os.path.join(OUTPUT_TEST, f"test_mask_{i}.png"), (pred.squeeze() * 255).astype(np.uint8))
        
        print(f"Processed test image {i+1}/{len(X_test)} - DSC: {metrics['DSC']:.4f}, IoU: {metrics['IoU']:.4f}")

    # Calculate average metrics for test set
    avg_metrics = {}
    for key in all_metrics[0].keys():
        if key != 'Image':
            values = [m[key] for m in all_metrics if not np.isnan(m[key])]
            avg_metrics[key] = np.mean(values) if values else np.nan

    print("\n" + "="*60)
    print("TEST SET - AVERAGE METRICS")
    print("="*60)
    for key, value in avg_metrics.items():
        print(f"{key}: {value:.4f}")

    # Save metrics to CSV
    df_test = pd.DataFrame(all_metrics)
    df_test.to_csv(os.path.join(OUTPUT_EVAL, "test_metrics.csv"), index=False)
    print(f"\nMetrics saved to: {os.path.join(OUTPUT_EVAL, 'test_metrics.csv')}")

# =========================
# TEST: Synthetic Images - Generate Segmentations Only
# =========================
print("\n" + "="*60)
print("GENERATING SEGMENTATIONS FOR SYNTHETIC IMAGES")
print("="*60)

if os.path.exists(SYNTH_DIR):
    synth_imgs = []
    # Check for images in synth directory (could be directly or in subfolders)
    for root, dirs, files in os.walk(SYNTH_DIR):
        for f in files:
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')):
                synth_imgs.append(os.path.join(root, f))
    
    synth_imgs = sorted(synth_imgs)
    
    if len(synth_imgs) > 0:
        synth_results = []
        for i, img_path in enumerate(synth_imgs):
            try:
                # Load and preprocess image
                img = preprocess_image(img_path)
                
                # Generate segmentation prediction
                pred = model.predict(np.expand_dims(img, 0), verbose=0)[0]
                pred = postprocess_prediction(pred)
                
                # Get original filename
                orig_filename = os.path.basename(img_path)
                
                # Save segmentation visualization
                plt.figure(figsize=(10, 4))
                
                plt.subplot(1, 2, 1)
                plt.title("Original Image")
                plt.imshow(img[:,:,0], cmap='gray')
                plt.axis('off')
                
                plt.subplot(1, 2, 2)
                plt.title("Predicted Mask")
                plt.imshow(pred.squeeze(), cmap='gray')
                plt.axis('off')
                
                plt.tight_layout()
                plt.savefig(os.path.join(OUTPUT_SYNTH, f"synth_segmentation_{i}.png"), dpi=150, bbox_inches='tight')
                plt.close()
                
                # Save just the prediction mask
                cv2.imwrite(os.path.join(OUTPUT_SYNTH, f"synth_mask_{i}.png"), (pred.squeeze() * 255).astype(np.uint8))
                
                synth_results.append({
                    'Image': orig_filename,
                    'Segmentation_Saved': f"synth_segmentation_{i}.png",
                    'Mask_Saved': f"synth_mask_{i}.png"
                })
                
                print(f"Processed synthetic image {i+1}/{len(synth_imgs)}: {orig_filename}")
                
            except Exception as e:
                print(f"Error processing synthetic image {img_path}: {e}")
                continue
        
        # Save synthetic results summary
        df_synth = pd.DataFrame(synth_results)
        df_synth.to_csv(os.path.join(OUTPUT_EVAL, "synthetic_predictions.csv"), index=False)
        print(f"\nGenerated predictions for {len(synth_imgs)} synthetic images")
        print(f"Results saved to: {os.path.join(OUTPUT_EVAL, 'synthetic_predictions.csv')}")
    else:
        print("No synthetic images found in:", SYNTH_DIR)
else:
    print(f"Synthetic directory not found: {SYNTH_DIR}")

# =========================
# SUMMARY
# =========================
print("\n" + "="*60)
print("PROCESSING COMPLETE - SUMMARY")
print("="*60)
print(f"Training samples: {len(X_train)}")
print(f"Validation samples: {len(X_val)}")
print(f"Test samples: {len(X_test)}")
print(f"Synthetic samples: {len(synth_imgs) if os.path.exists(SYNTH_DIR) else 0}")
print("\nOutput directories:")
print(f"  - Test segmentations: {OUTPUT_TEST}")
print(f"  - Synthetic segmentations: {OUTPUT_SYNTH}")
print(f"  - Evaluation results: {OUTPUT_EVAL}")
print("\nFiles generated:")
print(f"  - {os.path.join(OUTPUT_EVAL, 'test_metrics.csv')} (test metrics)")
print(f"  - {os.path.join(OUTPUT_EVAL, 'synthetic_predictions.csv')} (synthetic predictions list)")
print(f"  - {os.path.join(OUTPUT_EVAL, 'lung_model.h5')} (trained model)")
print("\n" + "="*60)