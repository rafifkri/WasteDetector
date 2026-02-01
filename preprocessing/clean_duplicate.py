import os
from PIL import Image
import imagehash
from tqdm import tqdm

def remove_duplicates(root_dir):
    hashes = {}
    duplicates = 0
    total_scanned = 0

    print(f"Memulai pembersihan duplikat di: {root_dir}")

    # Berjalan melalui setiap sub-folder (biological, plastic, etc.)
    for subdir, dirs, files in os.walk(root_dir):
        # Reset hash untuk setiap kategori (atau biarkan global jika mahu unik di semua kategori)
        # Di sini kita buat unik per sub-folder supaya tidak salah padam sampah yang mirip
        current_folder_hashes = {}
        
        for filename in tqdm(files, desc=f"Scanning {os.path.basename(subdir)}"):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                file_path = os.path.join(subdir, filename)
                total_scanned += 1
                
                try:
                    with Image.open(file_path) as img:
                        # Gunakan Difference Hash (dhash) - sangat efektif untuk resize/kompresi
                        h = str(imagehash.dhash(img))
                        
                    if h in current_folder_hashes:
                        # Jika hash sudah ada, bermakna ini duplikat
                        os.remove(file_path)
                        duplicates += 1
                    else:
                        current_folder_hashes[h] = file_path
                except Exception as e:
                    print(f"Error processing {file_path}: {e}")

    print(f"\nSelesai!")
    print(f"Total imej diimbas: {total_scanned}")
    print(f"Total duplikat dipadam: {duplicates}")
    print(f"Imej bersih yang tinggal: {total_scanned - duplicates}")

if __name__ == "__main__":
    raw_data_path = 'data/raw'
    remove_duplicates(raw_data_path)