import os
from PIL import Image
import imagehash
from tqdm import tqdm

def remove_split_duplicates(split_dir):
    # Hash global untuk mengecek lintas folder (train/val/test)
    global_hashes = {}
    duplicates_count = 0
    total_scanned = 0

    print(f"Memulai pembersihan duplikat di: {split_dir}")

    # Urutan scan: test dulu, lalu val, lalu train 
    # (Supaya kalau ada duplikat, kita utamakan simpan yang di folder test/val)
    phases = ['test', 'val', 'train']

    for phase in phases:
        phase_path = os.path.join(split_dir, phase)
        if not os.path.exists(phase_path):
            continue

        for root, dirs, files in os.walk(phase_path):
            for filename in tqdm(files, desc=f"Scanning {phase}/{os.path.basename(root)}"):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    file_path = os.path.join(root, filename)
                    total_scanned += 1
                    
                    try:
                        with Image.open(file_path) as img:
                            # Menggunakan dhash (Difference Hash)
                            h = str(imagehash.dhash(img))
                            
                        if h in global_hashes:
                            # Jika hash sudah ada di folder mana pun sebelumnya, hapus!
                            os.remove(file_path)
                            duplicates_count += 1
                        else:
                            global_hashes[h] = file_path
                    except Exception as e:
                        print(f"\nError processing {file_path}: {e}")

    print(f"\nSelesai!")
    print(f"Total imej diimbas: {total_scanned}")
    print(f"Total duplikat dipadam: {duplicates_count}")
    print(f"Imej unik yang tersisa: {total_scanned - duplicates_count}")

if __name__ == "__main__":
    split_data_path = 'data/split'
    remove_split_duplicates(split_data_path)