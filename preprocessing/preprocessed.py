import os
import shutil

# Path dataset raw
raw_dir = "data/raw"
processed_dir = "data/processed"

# Mapping folder ke 3 kategori utama
mapping = {
    'Organik': ['biological', 'compost', 'Daun_Kering'],
    'Anorganik': ['Kertas', 'Kardus', 'plastic', 'metal', 'Logam', 'Kaleng', 'Kaca', 'clothes', 'shoes'],
    'B3': ['battery', 'Residu']
}

# Buat folder processed
os.makedirs(processed_dir, exist_ok=True)
for category in mapping.keys():
    os.makedirs(os.path.join(processed_dir, category), exist_ok=True)

# Pindahkan file dari folder raw ke processed sesuai kategori
for category, folders in mapping.items():
    for folder in folders:
        folder_path = os.path.join(raw_dir, folder)
        if os.path.exists(folder_path):
            for file_name in os.listdir(folder_path):
                src_path = os.path.join(folder_path, file_name)
                dst_path = os.path.join(processed_dir, category, file_name)
                shutil.copy2(src_path, dst_path)  # copy2 untuk menjaga metadata
        else:
            print(f"Folder {folder_path} tidak ditemukan!")