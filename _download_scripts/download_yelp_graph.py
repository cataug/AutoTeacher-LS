
from pathlib import Path
import sys
import traceback

print("=" * 80)
print("Downloading Yelp Graph")
print("=" * 80)

print("Python:", sys.executable)

ROOT = Path("data")
ROOT.mkdir(exist_ok=True)

try:
    import torch
    print("torch:", torch.__version__)

    # Compatibility fix for PyTorch 2.6+ and PyG processed files
    _original_torch_load = torch.load

    def patched_torch_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return _original_torch_load(*args, **kwargs)

    torch.load = patched_torch_load

    from torch_geometric.datasets import Yelp
    print("torch_geometric Yelp import: OK")

    dataset = Yelp(root=str(ROOT / "YelpGraph"))

    print("Dataset downloaded/processed.")
    print("Dataset:", dataset)

    data = dataset[0]

    print("Data object loaded.")
    print(data)

    print("x:", data.x.shape if hasattr(data, "x") and data.x is not None else None)
    print("edge_index:", data.edge_index.shape if hasattr(data, "edge_index") else None)
    print("y:", data.y.shape if hasattr(data, "y") and data.y is not None else None)

    if hasattr(data, "train_mask"):
        print("train_mask:", data.train_mask.shape)
    if hasattr(data, "val_mask"):
        print("val_mask:", data.val_mask.shape)
    if hasattr(data, "test_mask"):
        print("test_mask:", data.test_mask.shape)

    print("=" * 80)
    print("Yelp Graph OK")
    print("=" * 80)

except Exception as e:
    print("=" * 80)
    print("FAILED")
    print("=" * 80)
    print(type(e).__name__ + ":", e)
    traceback.print_exc()
    raise
