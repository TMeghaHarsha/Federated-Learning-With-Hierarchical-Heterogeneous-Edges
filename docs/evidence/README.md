# Curated project evidence

This folder contains a small set of supporting files selected from the supplied `OELP` materials. It excludes duplicate source trees, unrelated documents, old slide exports, and cache files. The unmodified full folder is preserved locally at `local_only/OELP_original/`, which is excluded from Git by the repository `.gitignore`.

| File | Why it is included | How to interpret it |
|---|---|---|
| `Progress_Report_Homogeneous_Baseline.pdf` | Documents earlier project progress and the homogeneous baseline. | It is background and does not prove the heterogeneous methods ran at every client scale it mentions. |
| `Historical_Heterogeneous_Final_Report.pdf` | Preserves the final report and its theory/experiment comparison. | Historical source only; method labels and values conflict with the HPC log bundle. |
| `Historical_HPC_Run_Logs.pdf` | Records six historical heterogeneous runs, including per-round accuracy and loss. | Preserve original log labels; see `../EXPERIMENT_RESULTS.md` for the method mapping and metric caveats. |
| `Reference_Hierarchical_Coded_Gradient_Aggregation.pdf` | Provides relevant research background for hierarchical coded aggregation. | Reference paper, not evidence that the current implementation reproduces its system. |

The curated interpretation in [`../EXPERIMENT_RESULTS.md`](../EXPERIMENT_RESULTS.md) takes precedence over unsupported claims in historical slides or reports.
