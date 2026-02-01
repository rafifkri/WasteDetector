import torch
import os
import random
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from models import get_student_model

def run_random_inference(num_samples=9):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = 'output/predictions'
    test_dir = 'data/split/test'
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load Model
    classes = ['Anorganik', 'B3', 'Organik'] # Susunan ikut folder alphabet
    model = get_student_model(num_classes=3).to(device)
    model.load_state_dict(torch.load('weights/student_distilled.pth', map_location=device, weights_only=True))
    model.eval()

    # 2. Preprocessing
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 3. Ambil imej secara rawak dari semua sub-folder test
    all_images = []
    for root, dirs, files in os.walk(test_dir):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                all_images.append(os.path.join(root, file))
    
    samples = random.sample(all_images, min(num_samples, len(all_images)))

    # 4. Plotting
    plt.figure(figsize=(15, 10))
    
    for i, img_path in enumerate(samples):
        img_raw = Image.open(img_path).convert('RGB')
        img_tensor = transform(img_raw).unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = model(img_tensor)
            prob = torch.nn.functional.softmax(output, dim=1)
            conf, pred = torch.max(prob, 1)
        
        actual_label = img_path.split(os.sep)[-2]
        pred_label = classes[pred.item()]
        confidence = conf.item() * 100

        # Visualisasi
        plt.subplot(3, 3, i + 1)
        plt.imshow(img_raw)
        color = 'green' if pred_label == actual_label else 'red'
        plt.title(f"Actual: {actual_label}\nPred: {pred_label} ({confidence:.2f}%)", color=color)
        plt.axis('off')

    # 5. Simpan Hasil
    save_path = os.path.join(output_dir, 'random_test_results.png')
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Hasil visualisasi rawak disimpan di: {save_path}")
    plt.show()

if __name__ == "__main__":
    run_random_inference()