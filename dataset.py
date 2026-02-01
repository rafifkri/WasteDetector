import torch
import os
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, WeightedRandomSampler
import numpy as np

def get_data_loaders(data_dir, batch_size=32, num_workers=4):
    # Standar normalisasi ImageNet
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2), # Tambahan sedikit variasi
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    # Dataset
    train_ds = datasets.ImageFolder(os.path.join(data_dir, 'train'), train_transform)
    val_ds = datasets.ImageFolder(os.path.join(data_dir, 'val'), val_test_transform)
    test_ds = datasets.ImageFolder(os.path.join(data_dir, 'test'), val_test_transform)

    # Menangani Imbalance dengan WeightedRandomSampler
    targets = train_ds.targets
    class_count = np.unique(targets, return_counts=True)[1]
    weight = 1. / class_count
    samples_weight = torch.from_numpy(weight[targets])
    sampler = WeightedRandomSampler(samples_weight, len(samples_weight))

    # DataLoader dengan num_workers dan pin_memory
    # pin_memory=True membantu transfer data ke GPU lebih cepat
    train_loader = DataLoader(
        train_ds, 
        batch_size=batch_size, 
        sampler=sampler, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_ds, 
        batch_size=batch_size, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_ds, 
        batch_size=batch_size, 
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader, train_ds.classes