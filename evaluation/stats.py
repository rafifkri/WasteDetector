import os
from tabulate import tabulate # pip install tabulate

def check_raw_distribution(raw_path):
    if not os.path.exists(raw_path):
        print(f"Error: Folder {raw_path} tidak dijumpai!")
        return

    data_stats = []
    total_all = 0
    
    # Ambil semua folder dalam data/raw
    sub_folders = sorted([f for f in os.listdir(raw_path) if os.path.isdir(os.path.join(raw_path, f))])

    for sub in sub_folders:
        sub_path = os.path.join(raw_path, sub)
        # Kira fail imej sahaja
        images = [f for f in os.listdir(sub_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        count = len(images)
        data_stats.append([sub, count])
        total_all += count

    # Print dalam bentuk table yang kemas
    print("\n=== DISTRIBUSI DATASET PER SUB-KATEGORI ===")
    print(tabulate(data_stats, headers=['Sub-Kategori', 'Jumlah Imej'], tablefmt='grid'))
    print(f"TOTAL KESELURUHAN: {total_all} imej")
    
    # Tambah amaran jika ada folder kosong
    empty_folders = [s[0] for s in data_stats if s[1] == 0]
    if empty_folders:
        print(f"\n⚠️ Amaran! Folder berikut kosong: {empty_folders}")

if __name__ == "__main__":
    check_raw_distribution('data/raw')