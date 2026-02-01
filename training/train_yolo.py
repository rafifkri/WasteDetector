import os
from ultralytics import YOLO
import torch

def train():
    yaml_path = os.path.abspath('waste_data.yaml')
    
    if not os.path.exists(yaml_path):
        print(f"Error: Fail {yaml_path} tidak dijumpai!")
        return

    # Jika ingin melanjutkan yang terhenti di epoch 40, ganti 'yolov8n.pt' 
    # menjadi 'result_yolo_train/experiment_1/weights/last.pt'
    model = YOLO('yolov8n.pt') 
    device = 0 if torch.cuda.is_available() else 'cpu'

    model.train(
        data=yaml_path,
        epochs=100,
        imgsz=640,
        batch=16,
        workers=2,         # <--- Tambahkan ini: batasi agar RAM tidak meledak
        close_mosaic=10,   # <--- Tambahkan ini: mematikan mosaic di epoch 40-50
        device=device,
        patience=20,
        seed=42,
        project='result_yolo_train', 
        name='experiment_1',         
        exist_ok=True,
        cache=False        # <--- Tambahkan ini: jangan simpan dataset di RAM
    )
    print(f"\nLatihan tamat. Hasil disimpan dalam folder: result_yolo/experiment_1")

if __name__ == "__main__":
    train()