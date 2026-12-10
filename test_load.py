import torch
from inference import load_models

print("GPU:", torch.cuda.get_device_name(0))

models = load_models()

print("\nSUCCESS!")
print("All three checkpoints loaded.")
print("GPU memory used:", round(
    torch.cuda.memory_allocated(0) / 1024**3, 2
), "GB")
