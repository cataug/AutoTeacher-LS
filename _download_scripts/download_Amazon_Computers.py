
from pathlib import Path
import torch

Path('data').mkdir(exist_ok=True)

# PyTorch 2.6+ compatibility for PyG/OGB-style processed files
_original_torch_load = torch.load

def patched_torch_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _original_torch_load(*args, **kwargs)

torch.load = patched_torch_load

print("=" * 80)
print("Downloading / processing: Amazon-Computers")
print("=" * 80)


from torch_geometric.datasets import Amazon
dataset = Amazon(root='data/Amazon', name='Computers')
data = dataset[0]
print('Amazon-Computers OK')
print(data)
print('x:', data.x.shape)
print('edge_index:', data.edge_index.shape)
print('y:', data.y.shape)

