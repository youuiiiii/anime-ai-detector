from __future__ import annotations

from typing import Callable

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


CLASS_NAMES = ["ai", "human"]
IMAGE_SIZE = 224
FREQUENCY_SIZE = 64
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_image_tensor_transform() -> Callable:
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def _normalize_frequency_channel(channel: np.ndarray) -> np.ndarray:
    return (channel - channel.mean()) / (channel.std() + 1e-6)


def extract_dct_map_from_pil(image: Image.Image, dct_size: int = FREQUENCY_SIZE) -> torch.Tensor:
    gray = image.convert("L").resize((dct_size, dct_size))
    gray_np = np.array(gray, dtype=np.float32) / 255.0

    dct = cv2.dct(gray_np)
    dct[0, 0] = 0.0

    magnitude = np.log1p(np.abs(dct))
    magnitude = _normalize_frequency_channel(magnitude)
    return torch.tensor(magnitude, dtype=torch.float32).unsqueeze(0)


def extract_dct_rgb_map_from_pil(image: Image.Image, dct_size: int = FREQUENCY_SIZE) -> torch.Tensor:
    rgb = image.convert("RGB").resize((dct_size, dct_size))
    rgb_np = np.array(rgb, dtype=np.float32) / 255.0

    channels = []
    for channel_idx in range(3):
        dct = cv2.dct(rgb_np[:, :, channel_idx])
        dct[0, 0] = 0.0

        magnitude = np.log1p(np.abs(dct))
        channels.append(_normalize_frequency_channel(magnitude))

    return torch.tensor(np.stack(channels, axis=0), dtype=torch.float32)


def extract_fft_map_from_pil(image: Image.Image, fft_size: int = FREQUENCY_SIZE) -> torch.Tensor:
    gray = image.convert("L").resize((fft_size, fft_size))
    gray_np = np.array(gray, dtype=np.float32) / 255.0

    fft = np.fft.fft2(gray_np)
    fft_shift = np.fft.fftshift(fft)

    magnitude = np.log1p(np.abs(fft_shift))
    magnitude = _normalize_frequency_channel(magnitude)
    phase = np.angle(fft_shift) / np.pi

    return torch.tensor(np.stack([magnitude, phase], axis=0), dtype=torch.float32)


def extract_fft_rgb_map_from_pil(image: Image.Image, fft_size: int = FREQUENCY_SIZE) -> torch.Tensor:
    rgb = image.convert("RGB").resize((fft_size, fft_size))
    rgb_np = np.array(rgb, dtype=np.float32) / 255.0

    channels = []
    for channel_idx in range(3):
        fft = np.fft.fft2(rgb_np[:, :, channel_idx])
        fft_shift = np.fft.fftshift(fft)

        magnitude = np.log1p(np.abs(fft_shift))
        magnitude = _normalize_frequency_channel(magnitude)
        phase = np.angle(fft_shift) / np.pi
        channels.extend([magnitude, phase])

    return torch.tensor(np.stack(channels, axis=0), dtype=torch.float32)


class ResNet18Baseline(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.model = models.resnet18(weights=None)
        in_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model(images)


class ResNet18WithFrequencyMap(nn.Module):
    def __init__(self, num_classes: int = 2, freq_in_channels: int = 6):
        super().__init__()

        backbone = models.resnet18(weights=None)
        cnn_feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone

        self.cnn_head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(cnn_feature_dim, 256),
            nn.ReLU(inplace=True),
        )

        self.frequency_branch = nn.Sequential(
            nn.Conv2d(freq_in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64, 128),
            nn.ReLU(inplace=True),
        )

        self.classifier = nn.Sequential(
            nn.Linear(256 + 128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, images: torch.Tensor, frequency_maps: torch.Tensor) -> torch.Tensor:
        cnn_features = self.cnn_head(self.backbone(images))
        frequency_features = self.frequency_branch(frequency_maps)
        fused_features = torch.cat([cnn_features, frequency_features], dim=1)
        return self.classifier(fused_features)


def build_model(mode: str, num_classes: int = 2) -> nn.Module:
    if mode == "resnet":
        return ResNet18Baseline(num_classes=num_classes)
    if mode == "dct":
        return ResNet18WithFrequencyMap(num_classes=num_classes, freq_in_channels=1)
    if mode == "dct_rgb":
        return ResNet18WithFrequencyMap(num_classes=num_classes, freq_in_channels=3)
    if mode == "fft":
        return ResNet18WithFrequencyMap(num_classes=num_classes, freq_in_channels=2)
    if mode == "fft_rgb":
        return ResNet18WithFrequencyMap(num_classes=num_classes, freq_in_channels=6)

    raise ValueError("mode must be one of: resnet, dct, dct_rgb, fft, fft_rgb")


def _frequency_map_for_mode(image: Image.Image, mode: str) -> torch.Tensor:
    if mode == "dct":
        return extract_dct_map_from_pil(image)
    if mode == "dct_rgb":
        return extract_dct_rgb_map_from_pil(image)
    if mode == "fft":
        return extract_fft_map_from_pil(image)
    if mode == "fft_rgb":
        return extract_fft_rgb_map_from_pil(image)

    raise ValueError("frequency map is only available for frequency modes")


def predict_image(image_pil: Image.Image, model: nn.Module, device: torch.device, mode: str = "fft_rgb") -> dict:
    image = image_pil.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
    image_tensor = build_image_tensor_transform()(image).unsqueeze(0).to(device)

    with torch.no_grad():
        if mode == "resnet":
            outputs = model(image_tensor)
        else:
            frequency_map = _frequency_map_for_mode(image, mode).unsqueeze(0).to(device)
            outputs = model(image_tensor, frequency_map)

        probs = torch.softmax(outputs, dim=1)[0]

    pred_idx = torch.argmax(probs).item()
    predicted_label = CLASS_NAMES[pred_idx]

    return {
        "predicted_label": predicted_label,
        "display_label": "AI-generated" if predicted_label == "ai" else "Human-created",
        "confidence": float(probs[pred_idx].item()),
        "prob_ai": float(probs[0].item()),
        "prob_human": float(probs[1].item()),
    }
