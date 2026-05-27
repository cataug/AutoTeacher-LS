# AutoTeacher-LS

AutoTeacher-LS is an experimental framework for graph coreset selection and label-efficient node classification. The repository contains scripts, inspection utilities, aggregated experimental outputs, logs, and result tables for comparing AutoTeacher-LS against classical coreset and prototype-based selection baselines.

The repository intentionally does not include raw or processed dataset tensors. Large dataset files are excluded from version control and should be downloaded or regenerated using the provided scripts.

## Repository contents

```text
_download_scripts/
    Dataset download scripts and download logs.

_inspect_scripts/
    Dataset inspection scripts used to verify graph statistics, splits, labels, and file structure.

_dataset_reports/
    JSON and log summaries for each dataset.

coreset_results_auto_teacher_ls/
    Main AutoTeacher-LS experimental results.
    Includes per-dataset and per-seed CSV files, JSON leaderboards, and aggregated result tables.

coreset_results/
    Baseline coreset results.

coreset_results_auto_teacher/
    Previous AutoTeacher variant results.

coreset_results_fast_no_facility/
    Fast baseline results and PDF plots.

coreset_results_teacher_proto/
    Teacher/prototype baseline results.

*.ipynb
    Experiment and result-analysis notebooks.
```

## Method summary

AutoTeacher-LS studies automated coreset selection for graph-based semi-supervised learning. The framework evaluates node selection strategies under different labeling ratios and random seeds. The main AutoTeacher-LS selector is compared with several baselines, including random selection, herding, k-center, prototype-nearest selection, confidence/prototype-based selection, and related AutoTeacher variants.

The experimental setup focuses on graph node classification datasets and reports metrics such as test accuracy, macro-F1, selection time, class-balance deviation, diversity proxies, and coverage-based measures.

## Datasets

The datasets are not included in this repository because raw and processed graph files can be large. Use the provided download scripts or standard public sources.

| Dataset | Source / package | Notes |
|---|---|---|
| Cora | PyTorch Geometric Planetoid | Citation network benchmark |
| CiteSeer | PyTorch Geometric Planetoid | Citation network benchmark |
| PubMed | PyTorch Geometric Planetoid | Citation network benchmark |
| Amazon-Computers | PyTorch Geometric Amazon | Co-purchase graph |
| Amazon-Photo | PyTorch Geometric Amazon | Co-purchase graph |
| ogbn-arxiv | Open Graph Benchmark | Large citation graph |
| Reddit2 | PyTorch Geometric Reddit2 | Large social graph |
| YelpGraph | GraphSAINT / public graph benchmark sources | Large review graph |

Recommended installation sources:

- PyTorch Geometric datasets: https://pytorch-geometric.readthedocs.io/
- Open Graph Benchmark: https://ogb.stanford.edu/
- GraphSAINT datasets: https://github.com/GraphSAINT/GraphSAINT

## Why data files are excluded

The original working directory contains several large raw and processed dataset artifacts, including `.npy`, `.pt`, `.npz`, and compressed files. These files are excluded to keep the repository lightweight and suitable for GitHub. The repository keeps scripts, logs, aggregated tables, JSON leaderboards, and plots required to understand and reproduce the experiments.

Excluded examples:

```text
data/*/raw/*
data/*/processed/*
*.pt
*.npy
*.npz
*.gz
```

## Suggested environment

```bash
pip install torch torchvision torchaudio
pip install torch-geometric
pip install ogb
pip install numpy pandas scikit-learn matplotlib openpyxl tqdm
```

Depending on the CUDA/PyTorch version, PyTorch Geometric installation may require platform-specific wheels. See the official PyTorch Geometric installation guide.

## Basic workflow

### 1. Download datasets

```bash
python _download_scripts/download_Amazon_Computers.py
python _download_scripts/download_Amazon_Photo.py
python _download_scripts/download_reddit2.py
python _download_scripts/download_yelp_graph.py
```

For Planetoid and OGB datasets, use PyTorch Geometric / OGB loaders in the experiment scripts or notebooks.

### 2. Inspect dataset structure

```bash
python _inspect_scripts/inspect_Cora.py
python _inspect_scripts/inspect_CiteSeer.py
python _inspect_scripts/inspect_PubMed.py
python _inspect_scripts/inspect_Amazon_Computers.py
python _inspect_scripts/inspect_Amazon_Photo.py
python _inspect_scripts/inspect_ogbn_arxiv.py
python _inspect_scripts/inspect_Reddit2.py
python _inspect_scripts/inspect_Yelp_Graph.py
```

Inspection outputs are stored in `_dataset_reports/`.

### 3. Review AutoTeacher-LS results

Main outputs:

```text
coreset_results_auto_teacher_ls/all_results.csv
coreset_results_auto_teacher_ls/all_results_partial.csv
coreset_results_auto_teacher_ls/combined_auto_teacher_ls_results.xlsx
```

Per-dataset and per-seed result folders contain:

```text
dataset_info.json
leaderboard_auto_ls_r*.json
partial_results.csv
results.csv
```

### 4. Compare baselines

Comparison outputs are stored in:

```text
coreset_results/
coreset_results_auto_teacher/
coreset_results_fast_no_facility/
coreset_results_teacher_proto/
```

The `coreset_results_fast_no_facility/plots/` folder contains PDF plots for key metrics.

## Main result files

| File / folder | Purpose |
|---|---|
| `coreset_results_auto_teacher_ls/all_results.csv` | Main aggregated AutoTeacher-LS results |
| `coreset_results_auto_teacher_ls/combined_auto_teacher_ls_results.xlsx` | Spreadsheet version of aggregated results |
| `coreset_results_auto_teacher_ls/*/seed_*/results.csv` | Per-dataset, per-seed results |
| `coreset_results_auto_teacher_ls/*/seed_*/leaderboard_auto_ls_r*.json` | Selector leaderboard for a given labeling ratio |
| `_dataset_reports/*.json` | Dataset structure summaries |
| `_dataset_reports/*.log` | Human-readable inspection logs |
| `coreset_results_fast_no_facility/plots/*.pdf` | Metric plots for selected baselines |

## GitHub hygiene

The repository excludes raw datasets, processed tensors, caches, checkpoints, and large numerical arrays. Keep only source code, lightweight logs, result tables, JSON summaries, and final plots under version control.

## Citation note

If this repository accompanies a paper or workshop submission, cite the repository together with the corresponding manuscript. Add the final paper citation here after acceptance.

## License

Add a license before public release. MIT or Apache-2.0 are common choices for research code, but the final choice should depend on project and institutional requirements.
