import os
import shutil
from sklearn.model_selection import train_test_split

def prepare_yolo(val_size=0.2, test_size=0.1, seed=42):
    # Path asal
    image_source = 'data/processed' # Folder imej asal (berisi subfolder Organik, dsb)
    label_source = 'data/yolo_labels' # Folder .txt hasil AutoLabeler tadi
    
    # Path destinasi YOLO
    yolo_root = 'data/yolo_dataset'
    
    # Buat struktur folder YOLO
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(yolo_root, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(yolo_root, 'labels', split), exist_ok=True)

    # Kumpul semua imej yang ada fail labelnya
    valid_files = [f for f in os.listdir(label_source) if f.endswith('.txt')]
    if not valid_files:
        print(f"Tiada label .txt dijumpai dalam {label_source}")
        return

    # Pecahkan: train/val/test
    train_files, temp_files = train_test_split(
        valid_files, test_size=(val_size + test_size), random_state=seed
    )
    relative_test_size = test_size / (val_size + test_size)
    val_files, test_files = train_test_split(
        temp_files, test_size=relative_test_size, random_state=seed
    )

    def move_files(file_list, split):
        print(f"Menyusun data {split}...")
        for txt_file in file_list:
            # Cari nama imej (cuba .jpg, .png, .jpeg)
            base_name = os.path.splitext(txt_file)[0]
            found = False
            for ext in ['.jpg', '.png', '.jpeg']:
                # Cari imej dalam subfolder processed
                for sub in ['Anorganik', 'B3', 'Organik']:
                    img_src = os.path.join(image_source, sub, base_name + ext)
                    if os.path.exists(img_src):
                        # Copy Imej
                        shutil.copy(img_src, os.path.join(yolo_root, 'images', split, base_name + ext))
                        # Copy Label
                        shutil.copy(os.path.join(label_source, txt_file), 
                                    os.path.join(yolo_root, 'labels', split, txt_file))
                        found = True
                        break
                if found: break

    move_files(train_files, 'train')
    move_files(val_files, 'val')
    move_files(test_files, 'test')
    print(f"Siap! Data YOLO sedia di: {yolo_root}")

if __name__ == "__main__":
    prepare_yolo()