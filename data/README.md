# Data

This folder includes mapping tables, split definitions, eight patch graphs and the tRNA case study. For coordinate extraction, place external structures under `CSW_DATA`.

Use `experiments/zinc/study_splits.json` for the final zinc assignment. Original lists precede case-insensitive deduplication and sequence exclusions. There are 580 training and 70 validation structures, and 59 and 32 nonoverlapping test structures. The MMseqs2 exclusion requires at least 30% identity and at least 50% coverage of either partner.

| `CSW_DATA` subfolder | Source |
|---|---|
| `zinc/pdb_structures/` | PDB entries listed in `zinc/zinc_folds.json` (train, validation, 32-structure holdout), mmCIF format |
| `zinc/metal3d_testset/`, `zinc/metal3d_assemblies_train/`, `zinc/metal3d_assemblies_val/` | Metal3D test set and assemblies, Zenodo, https://doi.org/10.5281/zenodo.7015849 (see the Metal3D paper, https://doi.org/10.1038/s41467-023-37870-6); the assemblies used are listed in `zinc/metal3d_assemblies_*.txt` |
| `rna/` | CASP15 and CASP16 RNA models and references from the RNArank benchmark, https://yanglab.qd.sdu.edu.cn/RNArank/benchmark/ ; training decoys from rsRNASP |
| `docking/ftdmp_release/` | FTDMP protein–DNA docking release, https://doi.org/10.5281/zenodo.12804208 ; benchmark targets, https://doi.org/10.5281/zenodo.10517524 |

## Files in this folder

- `zinc/zinc_folds.json`: train, validation, and holdout PDB identifiers.
- `zinc/excluded_homologs.json`: training structures removed because they share at least 30% sequence identity over at least 50% coverage (MMseqs2) with a test structure.
- `rna/*.csv`: reference-structure, chain, and numbering mappings for CASP15 and CASP16. Targets with several deposited conformers (CASP15 R1136, R1138, R1149) keep one label per deposited reference.
- `trna_3l0u/3L0U.pdb`: the tRNA crystal structure of Figure 2.
