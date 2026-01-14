import os
from pathlib import Path
import multiprocessing as mp
import cv2
import numpy as np

INPUT_ROOT = Path(r"C:/Users/Asus/Desktop/CODE/MAIN_4/data/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone")
OUTPUT_ROOT = Path(r"C:/Users/Asus/Desktop/CODE/MAIN_4/data/CT_KIDNEY_TUMOR_CLAHE")
TARGET_SIZE = (224, 224)

CLASSES = ["Normal", "Tumor"]

def preprocess_worker(task):
    """Worker function for Windows multiprocessing"""
    in_path, out_path = task
    img = cv2.imread(str(in_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return False
    
    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    img = clahe.apply(img)
    
    # Process
    img = cv2.resize(img, TARGET_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB).astype(np.float32) / 255.0
    
    # Save
    os.makedirs(os.path.dirname(str(out_path)), exist_ok=True)
    np.save(str(out_path), img)
    return True

if __name__ == "__main__":
    mp.freeze_support()  # Windows fix
    
    tasks = []
    for cls in CLASSES:
        in_dir = INPUT_ROOT / cls
        out_dir = OUTPUT_ROOT / cls
        for jpg in in_dir.glob("*.jpg"):
            tasks.append((jpg, out_dir / f"{jpg.stem}_clahe.npy"))
    
    print(f"🚀 Processing {len(tasks)} images on {mp.cpu_count()} cores...")
    
    with mp.Pool(processes=8) as pool:
        results = pool.map(preprocess_worker, tasks)
    
    success = sum(results)
    print(f"✅ CLAHE complete! {success}/{len(tasks)} processed")
