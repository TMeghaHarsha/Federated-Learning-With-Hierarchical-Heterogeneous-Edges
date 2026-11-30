# Project analysis

## Goal

Study the tradeoff between client-to-helper communication, helper/master communication, decoding work, and federated model quality when clients have different erasure patterns. The simulation uses FEMNIST and a CNN with 214,590 trainable parameters.

## What one round does

1. Each client starts from the current global model and performs local SGD for the configured number of epochs.
2. The client flattens its resulting model parameters, weights them by its training-data share, splits the vector into chunks, and applies a linear coding matrix.
3. A generated failure pattern determines which coded chunks are available at helper nodes.
4. Clients with the same failure pattern are grouped. The helpers sum those clients' available coded chunks; the master decodes the group sum and combines the decoded group vectors.
5. The master loads the resulting weighted model and evaluates it on the concatenated client test partitions.

This implementation transmits weighted model parameters, which is FedAvg-style model aggregation. Some historical reports describe the payload as a gradient. Keep that distinction clear in project claims. The helper nodes are simulated in memory; there is no distributed networking, deployment, or measured wall-clock communication.

## The three current methods

| Script | Coding and erasure behavior | Intended tradeoff |
|---|---|---|
| `Hetero_Method1.py` | Separate code dimensions for groups with erasure levels `s1` and `s2`. | Tailors redundancy to each group; requires group-specific decoding. |
| `Hetero_Method2.py` | Uses `max(s1, s2)` as the common code target and adds artificial erasures to the more reliable group. | One code and decoding path, at the cost of discarding otherwise usable links. |
| `Hetero_Method3.py` | Uses one code sized for `max(s1, s2)`, while the two groups retain their natural erasure counts. | One code structure; the more reliable group uses fewer than the worst-case number of erasures. |

Method numbering in the historical HPC logs differs: there, Method 2 is worst-case common coding and Method 3 is forced erasure equalization. The current scripts and final report use the opposite numbering. Use the behavior names whenever comparing results.

## Coding model

The scripts construct real-valued matrices from an identity block and random integer rows, then check that every required square row submatrix has full numerical rank. This is a floating-point linear-code simulation. It is not a finite-field MDS implementation, and numerical rank checks should not be described as a formal finite-field MDS guarantee.

## Data split and reproducibility

The scripts randomly permute the dataset and distribute it approximately evenly across clients, then split each client's portion into train and test subsets. The `--iid` flag is parsed and displayed, but does not switch to writer-based or non-IID partitioning. The README and reports should not claim writer partitioning for these scripts.

The scripts also seed Python, NumPy, and PyTorch, but the saved result key omits several settings that affect a run, including seed, learning rate, dataset path, and group size. The `--output` argument does not control output-file creation. Preserve full commands and logs when running experiments.

## Correct aggregation behavior

For a shared failure pattern, each helper must first sum the coded payloads from all clients in that pattern. Because the code is linear, decoding that helper-side sum recovers the sum of the clients' weighted model vectors. The current root scripts now follow that pattern-level aggregation path. The previous root implementation decoded one representative client's payload and reused it for all clients with the same pattern, which did not recover their sum.

The older scripts in `OELP/Heterogenous codes` instead decoded every client's payload separately. That can recover the weighted sum, but it does not implement the report's helper-side aggregation model and has different decoding workload. Historical results should therefore be tied to their original code version, not silently attributed to the current root scripts.

## Limits of the simulation

- All clients participate in every round; client sampling is not modeled.
- Erasures are random fixed-size subsets per client, not a time-varying link-probability model.
- The helper/master path is simulated rather than deployed.
- The current evaluation evidence uses one seed for the logged configurations; it has no multi-seed uncertainty estimates.
- A single centralized-training or linear-model comparison is not included in the current root scripts.
