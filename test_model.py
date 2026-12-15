
import torch
from transformers import pipeline

# Hugging Face model
model_name = "google/owlvit-base-patch32"

# Select CPU or GPU
device = 0 if torch.cuda.is_available() else -1

print("Loading Hugging Face model...")

detector = pipeline(
    task="zero-shot-object-detection",
    model=model_name,
    device=device
)

print("Model loaded successfully!")
print("Ready for underwater object detection!")
