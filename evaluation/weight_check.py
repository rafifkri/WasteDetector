import torch
import os
from src.models import get_teacher_model, get_student_model

def get_model_size(model_path):
    size_bits = os.path.getsize(model_path)
    return size_bits / (1024 * 1024) # Tukar ke MB

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def run_check():
    # Load models
    teacher_path = 'weights/teacher_best.pth'
    student_path = 'weights/student_distilled.pth'
    
    teacher = get_teacher_model(num_classes=3)
    student = get_student_model(num_classes=3)
    
    print("=== MODEL WEIGHT ANALYSIS ===")
    
    # Check Parameters
    t_params = count_parameters(teacher)
    s_params = count_parameters(student)
    
    # Check File Size
    t_size = get_model_size(teacher_path)
    s_size = get_model_size(student_path)
    
    print(f"Teacher (ResNet-18):")
    print(f" - Parameters: {t_params:,}")
    print(f" - File Size  : {t_size:.2f} MB")
    
    print(f"\nStudent (MobileNetV2):")
    print(f" - Parameters: {s_params:,}")
    print(f" - File Size  : {s_size:.2f} MB")
    
    reduction = (1 - (s_size/t_size)) * 100
    print(f"\nKesimpulan: Model Student {reduction:.1f}% lebih ringan daripada Teacher.")

if __name__ == "__main__":
    run_check()