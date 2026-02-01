import torch
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import os
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from dataset import get_data_loaders
from models import get_student_model

def run_evaluation():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Buat folder output kalau belum ada
    output_dir = 'output'
    os.makedirs(output_dir, exist_ok=True)
    
    _, _, test_loader, classes = get_data_loaders('data/split')
    
    model = get_student_model(num_classes=3).to(device)
    
    # Gunakan weights_only=True untuk hilangkan warning Future
    model.load_state_dict(torch.load('weights/student_distilled.pth', map_location=device, weights_only=True))
    model.eval()

    y_true = []
    y_pred = []

    print("Sedang melakukan evaluasi pada dataset test...")
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())

    # 1. Simpan & Print Text Report
    report = classification_report(y_true, y_pred, target_names=classes)
    print("\n=== CLASSIFICATION REPORT ===")
    print(report)
    
    with open(os.path.join(output_dir, 'classification_report.txt'), 'w') as f:
        f.write(report)

    # 2. Plot & Simpan Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=classes, yticklabels=classes, cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix - Distilled MobileNetV2')
    
    # Simpan ke folder output
    save_path = os.path.join(output_dir, 'confusion_matrix.png')
    plt.savefig(save_path)
    print(f"\nGambar Confusion Matrix telah disimpan di: {save_path}")
    plt.show()

if __name__ == "__main__":
    run_evaluation()