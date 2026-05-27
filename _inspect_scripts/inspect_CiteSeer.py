
from pathlib import Path
import json
import sys
import traceback
import os

RESULT = {
    "name": "CiteSeer",
    "loader": "Planetoid",
    "root": "data/Planetoid",
    "status": "unknown",
    "error": None,
}

def human_bytes(n):
    try:
        n = float(n)
        for unit in ["B", "KB", "MB", "GB", "TB"]:
            if n < 1024:
                return f"{n:.2f} {unit}"
            n /= 1024
        return f"{n:.2f} PB"
    except Exception:
        return None

def dir_size(path):
    path = Path(path)
    total = 0
    if not path.exists():
        return 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except Exception:
                pass
    return total

def count_files(path):
    path = Path(path)
    if not path.exists():
        return 0
    return sum(1 for p in path.rglob("*") if p.is_file())

def tensor_info(x):
    if x is None:
        return None
    info = {}
    try:
        info["shape"] = list(x.shape)
    except Exception:
        info["shape"] = None
    try:
        info["dtype"] = str(x.dtype)
    except Exception:
        info["dtype"] = None
    try:
        info["numel"] = int(x.numel())
    except Exception:
        info["numel"] = None
    try:
        info["element_size"] = int(x.element_size())
        info["memory_bytes"] = int(x.numel() * x.element_size())
        info["memory_human"] = human_bytes(info["memory_bytes"])
    except Exception:
        info["element_size"] = None
        info["memory_bytes"] = None
        info["memory_human"] = None
    try:
        info["min"] = float(x.min().item())
        info["max"] = float(x.max().item())
    except Exception:
        info["min"] = None
        info["max"] = None
    return info

def data_summary(data):
    out = {}

    # Basic fields
    for attr in ["x", "edge_index", "edge_attr", "y", "pos"]:
        if hasattr(data, attr):
            out[attr] = tensor_info(getattr(data, attr))
        else:
            out[attr] = None

    # Basic graph sizes
    try:
        out["num_nodes"] = int(data.num_nodes)
    except Exception:
        out["num_nodes"] = None

    try:
        out["num_edges"] = int(data.num_edges)
    except Exception:
        out["num_edges"] = None

    try:
        out["num_node_features"] = int(data.num_node_features)
    except Exception:
        out["num_node_features"] = None

    try:
        out["is_undirected"] = bool(data.is_undirected())
    except Exception:
        out["is_undirected"] = None

    try:
        out["has_isolated_nodes"] = bool(data.has_isolated_nodes())
    except Exception:
        out["has_isolated_nodes"] = None

    try:
        out["has_self_loops"] = bool(data.has_self_loops())
    except Exception:
        out["has_self_loops"] = None

    # Masks
    masks = {}
    for mask_name in ["train_mask", "val_mask", "valid_mask", "test_mask"]:
        if hasattr(data, mask_name):
            m = getattr(data, mask_name)
            masks[mask_name] = tensor_info(m)
            try:
                masks[mask_name]["true_count"] = int(m.sum().item())
            except Exception:
                masks[mask_name]["true_count"] = None
    out["masks"] = masks

    # Label statistics
    if hasattr(data, "y") and data.y is not None:
        y = data.y
        try:
            y_flat = y.view(-1)
            out["num_labels_total"] = int(y_flat.numel())
            out["num_classes_approx"] = int(y_flat.max().item() + 1)
            out["unique_labels_count"] = int(y_flat.unique().numel())
        except Exception:
            out["num_labels_total"] = None
            out["num_classes_approx"] = None
            out["unique_labels_count"] = None

    # All available keys
    try:
        out["keys"] = list(data.keys())
    except Exception:
        out["keys"] = None

    return out

try:
    import torch

    # PyTorch 2.6+ compatibility
    _original_torch_load = torch.load

    def patched_torch_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return _original_torch_load(*args, **kwargs)

    torch.load = patched_torch_load

    RESULT["torch_version"] = torch.__version__

    root_path = Path("data/Planetoid")
    RESULT["root_exists"] = root_path.exists()
    RESULT["root_size_bytes"] = dir_size(root_path)
    RESULT["root_size_human"] = human_bytes(RESULT["root_size_bytes"])
    RESULT["root_file_count"] = count_files(root_path)
    RESULT["raw_exists"] = (root_path / "raw").exists()
    RESULT["processed_exists"] = (root_path / "processed").exists()

    loader = "Planetoid"
    kwargs = {"name": "CiteSeer"}

    if loader == "Planetoid":
        from torch_geometric.datasets import Planetoid
        dataset = Planetoid(root="data/Planetoid", **kwargs)

    elif loader == "Amazon":
        from torch_geometric.datasets import Amazon
        dataset = Amazon(root="data/Planetoid", **kwargs)

    elif loader == "Reddit2":
        from torch_geometric.datasets import Reddit2
        dataset = Reddit2(root="data/Planetoid")

    elif loader == "Yelp":
        from torch_geometric.datasets import Yelp
        dataset = Yelp(root="data/Planetoid")

    elif loader == "OGB":
        from ogb.nodeproppred import PygNodePropPredDataset
        dataset = PygNodePropPredDataset(name="CiteSeer", root="data/Planetoid")

        try:
            split_idx = dataset.get_idx_split()
            RESULT["split_idx"] = {
                k: list(v.shape) if hasattr(v, "shape") else str(type(v))
                for k, v in split_idx.items()
            }
            RESULT["split_sizes"] = {
                k: int(v.numel()) if hasattr(v, "numel") else None
                for k, v in split_idx.items()
            }
        except Exception as e:
            RESULT["split_idx_error"] = str(e)

    else:
        raise ValueError(f"Unknown loader: {loader}")

    RESULT["dataset_repr"] = str(dataset)
    RESULT["dataset_len"] = len(dataset)

    data = dataset[0]
    RESULT["data"] = data_summary(data)

    RESULT["status"] = "ok"

except Exception as e:
    RESULT["status"] = "failed"
    RESULT["error"] = type(e).__name__ + ": " + str(e)
    RESULT["traceback"] = traceback.format_exc()

out_json = Path("_dataset_reports\\CiteSeer.json")
out_json.write_text(json.dumps(RESULT, indent=2, ensure_ascii=False), encoding="utf-8")

print(json.dumps(RESULT, indent=2, ensure_ascii=False))
