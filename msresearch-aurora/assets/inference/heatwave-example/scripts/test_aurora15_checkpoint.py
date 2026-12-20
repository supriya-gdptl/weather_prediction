import torch
from aurora import AuroraV1p5

print("Creating Aurora 1.5 model...")

model = AuroraV1p5()

print("Loading checkpoint...")
model.load_checkpoint(
    "microsoft/aurora",
    "aurora-0.25-v1.5.ckpt"
)

model.eval()

print("Checkpoint loaded successfully!")