# Wastenet.lite

Fokus: deteksi sampah (YOLO), bounding box yang tepat, inference yang bagus, dan export ke mobile.

## Struktur project (rapih)
```
Wastenet.lite/
  preprocessing/       # data cleaning, balance, prepare YOLO
  training/            # train YOLO, student, teacher
  evaluation/          # evaluate, inference, stats
  export/              # export model untuk mobile
  models.py            # definisi model
  dataset.py           # dataset loader
  data/                # dataset & label (besar)
  output/              # hasil evaluasi/inference
  result_yolo_train/   # hasil training YOLO
  weights/             # model/weight
  notebook/            # eksperimen/EDA
  waste_data.yaml      # config YOLO
  requirements.txt
  README.md
```

Catatan: folder besar & model sudah di-ignore lewat .gitignore.

## Struktur penting
- `preprocessing/` : semua script data preparation
- `training/` : script training model
- `evaluation/` : script evaluate dan inference
- `export/` : script export untuk deployment
- `data/processed/` : dataset klasifikasi (subfolder per kelas)
- `data/yolo_labels/` : label YOLO hasil auto-label
- `data/yolo_dataset/` : dataset YOLO siap train (images/labels)
- `waste_data.yaml` : konfigurasi dataset YOLO

## Urutan eksekusi (step by step)

### 1. Setup awal
Install dependency:
```
pip install -r requirements.txt
```

### 2. EDA dan cek data (opsional tapi disarankan)
Buka notebook untuk analisis:
- notebook/EDA_Overview.ipynb: lihat distribusi kelas, pixel, ukuran gambar, cek imbalance
- notebook/EDA_Preprocessed.ipynb: mapping class dan setup path

### 3. Preprocessing data (jika belum)
Jalankan mapping class dari raw ke processed (ada di notebook/EDA_Preprocessed.ipynb cell 2), atau:
```
python preprocessing/preprocessed.py
```

### 4. Balance dataset (handle imbalance)
```
python preprocessing/balance_dataset.py
```
Hasil akan tersimpan di data/processed_balanced/

### 5. Auto-label atau siapkan label YOLO (jika belum punya label)
Jika perlu auto-label pakai classifier:
```
python preprocessing/auto_label.py
```
Hasil label akan tersimpan di data/yolo_labels/

### 6. Prepare dataset YOLO (split train/val/test)
```
python preprocessing/prepare_yolo.py
```
Dataset siap train akan ada di data/yolo_dataset/

### 7. Cek label YOLO (opsional)
Buka notebook untuk cek kualitas label:
- notebook/EDA_YOLO_Labels.ipynb: lihat statistik split, bounding box, visualisasi label

### 8. Training YOLO
```
python training/train_yolo.py
```
Model best.pt akan tersimpan di result_yolo_train/experiment_1/weights/

### 9. Evaluasi model YOLO
Buka notebook:
- notebook/Eval_YOLO.ipynb: laporan mAP, per-class AP otomatis

Atau jalankan inference random:
```
python evaluation/inference_yolo.py
```

### 10. Export untuk mobile
Model YOLO ke TorchScript:
```
python -c "from export.export_mobile import export_yolo_torchscript; export_yolo_torchscript()"
```

Model klasifikasi (jika ada):
```
python export/export_mobile.py
```

## Tips kualitas bounding box
- Pastikan label YOLO rapih dan konsisten (cek `data/yolo_labels/`).
- Tambah variasi data dan perbaiki label yang meleset.
- Train lebih lama dan gunakan `best.pt`.
