import splitfolders
import os

def run_split():
    input_folder = 'data/processed'
    output_folder = 'data/split'
    
    if not os.path.exists(input_folder):
        print("Folder processed tidak ditemukan! Jalankan notebook EDA dulu.")
        return

    # Split 80% Train, 10% Val, 10% Test
    splitfolders.ratio(input_folder, output=output_folder, 
                       seed=42, ratio=(.8, .1, .1), 
                       group_prefix=None, move=False)
    
    print(f"Data berhasil di-split ke {output_folder}")

if __name__ == "__main__":
    run_split()