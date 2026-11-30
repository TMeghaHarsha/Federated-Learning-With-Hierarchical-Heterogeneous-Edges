# Federated Learning with Hierarchical Heterogeneous Edges

This repository simulates federated learning with two client groups that have different client-to-helper erasure patterns. It compares three ways to code client model updates for a helper layer:

1. **Separate group codes** (`Hetero_Method1.py`): each group uses a code sized for its erasure tolerance.
2. **Forced erasure equalization** (`Hetero_Method2.py`): clients in the more reliable group are given additional simulated erasures, so both groups use the worst-case code.
3. **Worst-case common code** (`Hetero_Method3.py`): both groups use a worst-case code while their natural erasure counts remain different.

The scripts train a FEMNIST CNN locally, weight each client's model parameters by its training-set size, simulate coded transmissions and helper aggregation, and evaluate the global model. This is a simulation: helpers are in-memory data structures, not separate processes or networked machines.

## Project guide

- [Project analysis and method definitions](docs/PROJECT_ANALYSIS.md)
- [Existing results and interpretation](docs/EXPERIMENT_RESULTS.md)
- [Repository map and provenance notes](docs/REPOSITORY_GUIDE.md)
- [Curated evidence and report index](docs/evidence/README.md)
- [Historical run logs](docs/evidence/Historical_HPC_Run_Logs.pdf)
- [Historical final report](docs/evidence/Historical_Heterogeneous_Final_Report.pdf)

## Requirements and data

The scripts use Python, PyTorch, Hugging Face `datasets`, NumPy, and torchvision. Install the pinned dependencies with:

```bash
pip install -r requirements.txt
```

Each script expects a Hugging Face dataset saved locally at `femnist_data` by default, with a `train` split and `image` and `character` fields. Supply another saved dataset path with `--dataset`. Dataset acquisition and preparation are not automated by the experiment scripts.

The scripts import `fcntl` for result-file locking, so run them in a Linux environment such as the project's HPC environment or WSL. The pinned PyTorch packages target CUDA 12.1; adapt dependency installation if your environment differs.

## Running an experiment

Example, from the repository root:

```bash
python Hetero_Method1.py --ne 64 --nh 6 --s1 1 --s2 3 --r 20 --seed 42 --dataset femnist_data
python Hetero_Method2.py --ne 64 --nh 6 --s1 1 --s2 3 --r 20 --seed 42 --dataset femnist_data
python Hetero_Method3.py --ne 64 --nh 6 --s1 1 --s2 3 --r 20 --seed 42 --dataset femnist_data
```

The scripts write accuracy and communication summaries to method-specific pickle files in the current working directory. The `--output` argument is currently printed but does not select a log file. Saved-result keys omit some settings, so separate runs can overwrite one another; preserve each stdout log and record the full command/configuration.

## Result status

The curated evidence folder contains selected historical reports and logs. They document past progress, but their Method 2/3 labels differ from the current scripts, and their communication and decode-operation figures are not consistently reconciled with the stated formulas. See [the results notes](docs/EXPERIMENT_RESULTS.md) before using those numbers as claims. No experiments were rerun for this repository update. The uncurated source materials are preserved locally and are intentionally absent from this repository.
