import torch
from torchvision import transforms
from PIL import Image
import os
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from models import get_student_model

def inference_hierarchy():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_student_model(num_classes=3).to(device)
    
    # Load model dengan safe load
    model.load_state_dict(torch.load('weights/student_distilled.pth', map_location=device, weights_only=True))
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Mapping untuk rujukan (supaya model tahu sub-folder tu kategori apa)
    mapping = {
        'Organik': ['biological', 'compost', 'Daun_Kering'],
        'Anorganik': ['Kertas', 'Kardus', 'plastic', 'metal', 'Logam', 'Kaleng', 'Kaca', 'clothes', 'shoes'],
        'B3': ['battery', 'Residu']
    }
    
    classes = ['Anorganik', 'B3', 'Organik'] # Susunan ikut training
    raw_dir = 'data/raw'

    print(f"\n{'Sub-Kategori':<15} | {'Kelas Induk':<12} | {'Akurasi':<10}")
    print("-" * 45)

    for main_cat, sub_dirs in mapping.items():
        for sub in sub_dirs:
            folder_path = os.path.join(raw_dir, sub)
            if not os.path.exists(folder_path): continue
            
            total = 0
            correct = 0
            files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            if not files: continue

            for img_name in files:
                img_path = os.path.join(folder_path, img_name)
                try:
                    img = Image.open(img_path).convert('RGB')
                    img = transform(img).unsqueeze(0).to(device)
                    
                    with torch.no_grad():
                        output = model(img)
                        _, predicted = torch.max(output, 1)
                        
                    if classes[predicted.item()] == main_cat:
                        correct += 1
                    total += 1
                except:
                    continue
            
            acc = (correct / total) * 100 if total > 0 else 0
            print(f"{sub:<15} | {main_cat:<12} | {acc:.2f}%")

if __name__ == "__main__":
    inference_hierarchy()