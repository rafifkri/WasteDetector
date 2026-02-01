import torch
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from models import get_student_model
import os
from ultralytics import YOLO

def export_to_mobile():
    # 1. Setup
    device = torch.device("cpu") # Mobile selalunya bermula dengan CPU/NPU
    model_path = 'weights/student_distilled.pth'
    export_path = 'weights/waste_model_mobile.ptl' # .ptl untuk PyTorch Lite
    
    if not os.path.exists(model_path):
        print("Model Student tidak dijumpai!")
        return

    # 2. Load Model
    model = get_student_model(num_classes=3).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 3. Create Dummy Input
    # Model perlukan contoh input (1 imej, 3 channel, 224x224) untuk 'trace' graf
    dummy_input = torch.rand(1, 3, 224, 224)

    # 4. Trace & Optimize for Mobile
    print("Sedang menukar model ke TorchScript (Lite)...")
    traced_script_module = torch.jit.trace(model, dummy_input)
    
    # Optimize untuk penggunaan CPU mobile (Lite Interpreter)
    from torch.utils.mobile_optimizer import optimize_for_mobile
    optimized_model = optimize_for_mobile(traced_script_module)

    # 5. Save
    optimized_model._save_for_lite_interpreter(export_path)
    
    print(f"Berjaya! Model mobile disimpan di: {export_path}")
    print(f"Saiz asal: {os.path.getsize(model_path)/(1024*1024):.2f} MB")
    print(f"Saiz mobile: {os.path.getsize(export_path)/(1024*1024):.2f} MB")


def export_yolo_torchscript(model_path='result_yolo_train/experiment_1/weights/best.pt', imgsz=640):
    if not os.path.exists(model_path):
        print(f"Model YOLO tidak dijumpai: {model_path}")
        return

    model = YOLO(model_path)
    print("Sedang export YOLO ke TorchScript...")
    export_result = model.export(format='torchscript', imgsz=imgsz, device='cpu')
    print(f"Export siap: {export_result}")

if __name__ == "__main__":
    export_to_mobile()