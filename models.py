import torch.nn as nn
from torchvision import models

def get_teacher_model(num_classes=3):
    # ResNet18 sebagai Teacher
    model = models.resnet18(weights='DEFAULT')
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

def get_student_model(num_classes=3):
    # MobileNetV2 sebagai Student
    model = models.mobilenet_v2(weights='DEFAULT')
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model