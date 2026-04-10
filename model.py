import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights
from PIL import Image
import os
import io

CLASS_NAMES = [
    "normal", "pneumonia", "tuberculosis", "nodule"
]

class Classifier(nn.Module):
    def __init__(self, num_classes=len(CLASS_NAMES)):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        in_feats = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_feats, num_classes)

    def forward(self, x):
        return self.backbone(x)

preprocess = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

def load_model():           # ← line 41
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)   # ← indented
    num_ftrs = model.fc.in_features
    model.fc = torch.nn.Linear(num_ftrs, len(CLASS_NAMES))
    model.eval()
    return model

def prepare_image(image_bytes: bytes, target_size=(224, 224)):
    """
    Prepare raw image bytes for model input.
    """
    try:
        # Wrap bytes in BytesIO so PIL can read them as a file-like object
        img_stream = io.BytesIO(image_bytes)
        img = Image.open(img_stream).convert("RGB")
        
        # Your preprocessing pipeline (match what you trained with!)
        transform = transforms.Compose([
            transforms.Resize(target_size),
            transforms.CenterCrop(target_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225]),
        ])
        
        input_tensor = transform(img).unsqueeze(0)  # add batch dimension
        return input_tensor
    
    except Exception as e:
        print("Error in prepare_image:", str(e))
        raise
