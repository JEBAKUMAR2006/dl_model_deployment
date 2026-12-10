
import torch
from pathlib import Path

model_dir = Path("models")

for path in model_dir.glob("*.pth"):
    print(f"\n{'='*60}")
    print("FILE:", path.name)

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    if isinstance(checkpoint, dict):
        state = checkpoint.get(
            "state_dict",
            checkpoint.get("model_state_dict", checkpoint)
        )

        print("Number of parameters:", len(state))

        for key, value in list(state.items())[:8]:
            if isinstance(value, torch.Tensor):
                print(key, tuple(value.shape))
            else:
                print(key, type(value))
    else:
        print("Checkpoint type:", type(checkpoint))
