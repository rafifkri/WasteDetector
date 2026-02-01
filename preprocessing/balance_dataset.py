import os
import random
from pathlib import Path
from PIL import Image
import shutil
from tqdm import tqdm
import numpy as np

def augment_image(img):
    """Augmentasi sederhana untuk balance dataset"""
    augmented = []
    
    # Original
    augmented.append(img)
    
    # Horizontal flip
    augmented.append(img.transpose(Image.FLIP_LEFT_RIGHT))
    
    # Rotation
    augmented.append(img.rotate(15, fillcolor=(255, 255, 255)))
    augmented.append(img.rotate(-15, fillcolor=(255, 255, 255)))
    
    # Brightness adjustment
    from PIL import ImageEnhance
    enhancer = ImageEnhance.Brightness(img)
    augmented.append(enhancer.enhance(1.2))
    augmented.append(enhancer.enhance(0.8))
    
    return augmented

def balance_dataset(source_dir='data/processed', target_dir='data/processed_balanced', target_ratio=3.0):
    """
    Balance dataset dengan augmentasi
    target_ratio: ratio maksimal antara kelas mayoritas dan minoritas
    """
    source_path = Path(source_dir)
    target_path = Path(target_dir)
    
    # Hitung jumlah gambar per kelas
    class_counts = {}
    for cls_folder in source_path.iterdir():
        if cls_folder.is_dir():
            images = list(cls_folder.glob('*.jpg')) + list(cls_folder.glob('*.jpeg')) + list(cls_folder.glob('*.png'))
            class_counts[cls_folder.name] = len(images)
    
    max_count = max(class_counts.values())
    target_count = int(max_count / target_ratio)
    
    print(f"Max count: {max_count}")
    print(f"Target count untuk kelas minoritas: {target_count}")
    print(f"Class distribution: {class_counts}")
    
    # Proses setiap kelas
    for cls_name, current_count in class_counts.items():
        cls_source = source_path / cls_name
        cls_target = target_path / cls_name
        cls_target.mkdir(parents=True, exist_ok=True)
        
        images = list(cls_source.glob('*.jpg')) + list(cls_source.glob('*.jpeg')) + list(cls_source.glob('*.png'))
        
        if current_count >= target_count:
            # Kelas sudah cukup, copy saja
            print(f"\n{cls_name}: sudah cukup ({current_count}), copy semua")
            for img_path in tqdm(images, desc=f"Copy {cls_name}"):
                shutil.copy2(img_path, cls_target / img_path.name)
        else:
            # Perlu augmentasi
            need_more = target_count - current_count
            print(f"\n{cls_name}: perlu augmentasi dari {current_count} ke {target_count}")
            
            # Copy original dulu
            for img_path in images:
                shutil.copy2(img_path, cls_target / img_path.name)
            
            # Augmentasi untuk tambahan
            aug_count = 0
            while aug_count < need_more and images:
                img_path = random.choice(images)
                try:
                    img = Image.open(img_path).convert('RGB')
                    augmented = augment_image(img)
                    
                    # Save augmented (skip first karena itu original)
                    for idx, aug_img in enumerate(augmented[1:], 1):
                        if aug_count >= need_more:
                            break
                        save_name = f"{img_path.stem}_aug{aug_count}_{idx}{img_path.suffix}"
                        aug_img.save(cls_target / save_name)
                        aug_count += 1
                except Exception as e:
                    print(f"Error augmenting {img_path}: {e}")
                    continue
            
            print(f"Total setelah augmentasi: {len(list(cls_target.glob('*')))}")
    
    print(f"\nDataset balanced tersimpan di: {target_path}")

if __name__ == "__main__":
    # Adjust target_ratio sesuai kebutuhan
    # 3.0 = maksimal 3x lipat antara mayoritas dan minoritas
    balance_dataset(target_ratio=3.0)
