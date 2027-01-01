"""The three backbones behind one interface: forward(x in 0-1) -> raw outputs (B, n_out)."""
import os

import torch
from torch import nn

import data

os.environ.setdefault("YOLO_CONFIG_DIR", str(data.ROOT / ".venv" / "ultralytics"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
NAMES = ("yolov8s-cls", "resnet18", "swin_t")


class Net(nn.Module):
    def __init__(self, name, n_out, dropout):
        super().__init__()
        self.is_yolo = name == "yolov8s-cls"
        mean, std = IMAGENET
        if self.is_yolo:
            from ultralytics import YOLO
            mean, std = [0.0] * 3, [1.0] * 3  # YOLOv8-cls expects plain 0-1 input
            self.net = YOLO(str(data.ROOT / "weights/yolov8s-cls.pt")).model.float()
            self.net.requires_grad_(True)
            block = self.net.model[-1]
            block.drop.p = dropout
            block.linear = self.head = nn.Linear(block.linear.in_features, n_out)
        elif name == "resnet18":
            from torchvision.models import ResNet18_Weights, resnet18
            self.net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            self.head = nn.Linear(self.net.fc.in_features, n_out)
            self.net.fc = nn.Sequential(nn.Dropout(dropout), self.head)
        elif name == "swin_t":
            from torchvision.models import Swin_T_Weights, swin_t
            self.net = swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)
            self.head = nn.Linear(self.net.head.in_features, n_out)
            self.net.head = nn.Sequential(nn.Dropout(dropout), self.head)
        else:
            raise ValueError(name)
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        y = self.net((x - self.mean) / self.std)
        if self.is_yolo and not self.training:
            # eval() returns (softmax, logits); older ultralytics return softmax only
            if not (isinstance(y, tuple) and len(y) == 2):
                raise RuntimeError("Unexpected YOLO eval output; run with .venv (ultralytics 8.4.268)")
            y = y[1]
        return y

    def param_groups(self, lr_backbone, lr_head):
        head = {id(p) for p in self.head.parameters()}
        return [{"params": [p for p in self.parameters() if id(p) not in head], "lr": lr_backbone},
                {"params": list(self.head.parameters()), "lr": lr_head}]
