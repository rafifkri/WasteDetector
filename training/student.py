import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import os
from tqdm import tqdm
from src.dataset import get_data_loaders
from src.models import get_teacher_model, get_student_model

# 1. Update fungsi loss untuk terima bobot kelas
def distillation_loss(student_outputs, labels, teacher_outputs, T=3.0, alpha=0.5, weight=None):
    # Hard Loss menggunakan CrossEntropy dengan bobot kelas
    hard_loss = F.cross_entropy(student_outputs, labels, weight=weight)
    
    # Soft Loss (KL Divergence) - Taburan probabiliti dari Teacher
    soft_loss = nn.KLDivLoss(reduction='batchmean')(
        F.log_softmax(student_outputs / T, dim=1),
        F.softmax(teacher_outputs / T, dim=1)
    ) * (alpha * T * T) + (1. - alpha) * hard_loss
    
    return soft_loss

def run_distillation():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Menggunakan peranti: {device}")

    # Hyperparameters
    num_epochs = 20
    batch_size = 128
    lr = 1e-4
    T = 3.0
    alpha = 0.7
    num_workers = 4

    # 2. Setup Bobot Kelas (Sama seperti Teacher)
    # [Anorganik, B3, Organik]
    class_weights = torch.tensor([1.0, 10.0, 12.0]).to(device)

    train_loader, val_loader, _, _ = get_data_loaders(
        'data/split', 
        batch_size=batch_size, 
        num_workers=num_workers
    )

    # Load Teacher
    teacher = get_teacher_model(num_classes=3).to(device)
    teacher_path = 'weights/teacher_garbage_best.pth'
    
    if not os.path.exists(teacher_path):
        print(f"Error: Fail {teacher_path} tidak dijumpai!")
        return
        
    teacher.load_state_dict(torch.load(teacher_path, map_location=device, weights_only=True))
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False

    # Init Student
    student = get_student_model(num_classes=3).to(device)
    optimizer = optim.Adam(student.parameters(), lr=lr)
    
    scaler = torch.cuda.amp.GradScaler() 
    
    best_acc = 0.0
    print(f"Memulai Distillation dengan Class Weights: {class_weights.tolist()}...")
    
    for epoch in range(num_epochs):
        student.train()
        running_loss = 0.0
        train_bar = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{num_epochs}] Distilling")
        
        for images, labels in train_bar:
            images, labels = images.to(device), labels.to(device)
            
            with torch.no_grad():
                teacher_outputs = teacher(images)
            
            optimizer.zero_grad()
            
            with torch.cuda.amp.autocast():
                student_outputs = student(images)
                # 3. Masukkan class_weights ke dalam loss
                loss = distillation_loss(student_outputs, labels, teacher_outputs, T, alpha, weight=class_weights)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            running_loss += loss.item()
            train_bar.set_postfix(loss=loss.item())

        # --- Validation Phase ---
        student.eval()
        correct, total = 0, 0
        val_bar = tqdm(val_loader, desc=f"Epoch [{epoch+1}/{num_epochs}] Validation")
        
        with torch.no_grad():
            for images, labels in val_bar:
                images, labels = images.to(device), labels.to(device)
                with torch.cuda.amp.autocast():
                    outputs = student(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                val_bar.set_postfix(acc=(100 * correct / total))

        acc = 100 * correct / total
        print(f'Epoch {epoch+1} Selesai: Loss: {running_loss/len(train_loader):.4f}, Val Acc: {acc:.2f}%')

        if acc > best_acc:
            best_acc = acc
            torch.save(student.state_dict(), 'weights/student_garbage_distilled.pth')
            print(f"--> Student terbaik disimpan! (Acc: {acc:.2f}%)")
        print("-" * 40)

if __name__ == "__main__":
    run_distillation()