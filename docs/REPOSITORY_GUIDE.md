# Repository map and provenance

## Current experiment entry points

- `Hetero_Method1.py` - separate code per client group.
- `Hetero_Method2.py` - forced erasure equalization.
- `Hetero_Method3.py` - common worst-case code.
- `requirements.txt` - pinned Python dependencies.
- `README.md` - setup and navigation.

## Curated evidence

`docs/evidence/` holds only files that support the project story or historical results:

- `Historical_HPC_Run_Logs.pdf` - combined stdout for six heterogeneous runs.
- `Historical_Heterogeneous_Final_Report.pdf` - the report's theoretical and experimental tables; retain as historical evidence because figures and method labels conflict with the run logs.
- `Progress_Report_Homogeneous_Baseline.pdf` - project progress and earlier homogeneous-baseline work.
- `Reference_Hierarchical_Coded_Gradient_Aggregation.pdf` - relevant background paper.

`local_only/OELP_original/` preserves the supplied folder unchanged, including duplicate code versions, duplicate slide exports, unrelated documents, and generated cache files. `.gitignore` excludes that archive so it will not be included in a future Git commit. Use the root scripts and `docs/` as the publishable project entry point.

## Provenance warning

The repository root is not currently a Git checkout and has no configured remote. There is no commit history or remote branch information here to identify which archived code revision generated the HPC logs. The logs also label Method 2 and Method 3 differently from the current root scripts. Future experiments should record a commit hash (or source-file checksums), exact command line, full configuration, dataset preparation, and separate machine-readable results for each run.
