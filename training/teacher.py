import torch
import torch.nn as nn
import torch.optim as optim
from src.dataset import get_data_loaders
from src.models import get_teacher_model
import os
from tqdm import tqdm  # Tambah tqdm

def train():
    # Setup Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Menggunakan peranti: {device}")
    
    # Hyperparameters
    num_epochs = 25
    batch_size = 64
    lr = 1e-4
    num_workers = 4  # Tambah num_workers (sesuaikan dengan CPU core kau)
    
    # Load Data 
    # Pastikan src/dataset.py kau sudah update untuk terima num_workers
    train_loader, val_loader, _, _ = get_data_loaders('data/split', batch_size, num_workers=num_workers)
    
    # Initialize Model
    model = get_teacher_model(num_classes=3).to(device)
    
    # Loss & Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_acc = 0.0
    
    print("Memulai Training Teacher (ResNet-18)...")
    
    for epoch in range(num_epochs):
        # --- Training Phase ---
        model.train()
        running_loss = 0.0
        
        # Tambah tqdm pada loop training
        train_bar = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{num_epochs}] Training")
        
        for images, labels in train_bar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            # Update bar info
            train_bar.set_postfix(loss=loss.item())
            
        # --- Validation Phase ---
        model.eval()
        correct = 0
        total = 0
        
        val_bar = tqdm(val_loader, desc=f"Epoch [{epoch+1}/{num_epochs}] Validation")
        
        with torch.no_grad():
            for images, labels in val_bar:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                # Update bar info
                val_bar.set_postfix(acc=(100 * correct / total))
        
        acc = 100 * correct / total
        print(f'Selesai Epoch {epoch+1}: Loss: {running_loss/len(train_loader):.4f}, Val Acc: {acc:.2f}%')
        
        # Simpan model terbaik
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), 'weights/teacher_garbage_best.pth')
            print(f"--> Model terbaik disimpan! (Acc: {acc:.2f}%)")
        print("-" * 30)

if __name__ == "__main__":
    os.makedirs('weights', exist_ok=True)
    train()