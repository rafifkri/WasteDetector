import torch
import cv2
import os
from ultralytics import YOLO
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from models import get_student_model
from torchvision import transforms
from PIL import Image

class AutoLabeler:
    def __init__(self, student_weights):
        # 1. Load YOLO untuk cari "objek" (Generic Detector)
        self.detector = YOLO('yolov8n.pt') 
        
        # 2. Load Student Model kau untuk "Klasifikasi"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classifier = get_student_model(num_classes=3).to(self.device)
        self.classifier.load_state_dict(torch.load(student_weights, map_location=self.device))
        self.classifier.eval()
        
        self.classes = ['Anorganik', 'B3', 'Organik']
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def label_dataset(self, input_root, output_label_dir):
        os.makedirs(output_label_dir, exist_ok=True)
        
        for root, dirs, files in os.walk(input_root):
            for file in files:
                if not file.lower().endswith(('.png', '.jpg', '.jpeg')): continue
                
                img_path = os.path.join(root, file)
                img = cv2.imread(img_path)
                h, w, _ = img.shape
                
                # Step 1: Detect Objects guna YOLO
                results = self.detector(img, conf=0.25, verbose=False)
                
                label_lines = []
                for box in results[0].boxes:
                    # Dapatkan koordinat (xyxy)
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    
                    # Step 2: Crop objek tersebut
                    crop = img[int(y1):int(y2), int(x1):int(x2)]
                    if crop.size == 0: continue
                    
                    # Step 3: Classify guna Student Model kau
                    crop_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                    crop_tensor = self.transform(crop_pil).unsqueeze(0).to(self.device)
                    
                    with torch.no_grad():
                        out = self.classifier(crop_tensor)
                        _, pred = torch.max(out, 1)
                    
                    # Step 4: Convert ke format YOLO (normalized xywh)
                    x_center = ((x1 + x2) / 2) / w
                    y_center = ((y1 + y2) / 2) / h
                    bw = (x2 - x1) / w
                    bh = (y2 - y1) / h
                    
                    label_lines.append(f"{pred.item()} {x_center} {y_center} {bw} {bh}")
                
                # Simpan fail .txt
                if label_lines:
                    txt_name = os.path.splitext(file)[0] + ".txt"
                    with open(os.path.join(output_label_dir, txt_name), 'w') as f:
                        f.write("\n".join(label_lines))

if __name__ == "__main__":
    labeler = AutoLabeler('weights/student_distilled.pth')
    labeler.label_dataset('data/processed', 'data/yolo_labels')
    print("Auto-Labeling selesai! Sila semak folder data/yolo_labels")