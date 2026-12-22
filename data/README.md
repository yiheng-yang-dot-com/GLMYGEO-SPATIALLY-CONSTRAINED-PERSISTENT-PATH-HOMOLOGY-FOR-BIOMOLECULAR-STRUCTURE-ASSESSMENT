# Data and methods

The repository contains the inputs for score-based reproduction. Set `CSW_DATA` only when rebuilding from external coordinates. Its default is `public_data/` in the repository root.

## RNA

- [RNArank benchmark](https://yanglab.qd.sdu.edu.cn/RNArank/benchmark/) supplies CASP15 and CASP16 models and references. Place the archives in `rna/` under `CSW_DATA`. The [mapping files](rna/) record chains, numbering and reference choices. R1136, R1138 and R1149 have multiple deposited references. Published comparisons in [main_comparison.csv](../results/rna/main_comparison.csv) come from [RNArank](https://doi.org/10.1038/s42003-026-09582-2), Supplementary Tables 4 and 5.
- The 1,502 auxiliary training models come from the [rsRNASP decoy set](https://github.com/Tan-group/rsRNASP). See the [RNA protocol](../experiments/rna/README.md) for the directory layout. The statistical potentials are [DFIRE-RNA](https://doi.org/10.1089/cmb.2019.0251), [rsRNASP](https://doi.org/10.1016/j.bpj.2021.11.016) and [cgRNASP](https://doi.org/10.1093/nargab/lqad016).
- [Figure 3 inputs](trna_3l0u/) include [PDB 3L0U](https://www.rcsb.org/structure/3L0U), its [FR3D base pairs](https://rna.bgsu.edu/rna3dhub/pdb/3L0U/interactions/fr3d/basepairs/csv) and the 3dRNA decoy. The [eight patch graphs](patch_graphs/) use models from [3dRNA](https://doi.org/10.1038/srep00734), [FARFAR2](https://doi.org/10.1016/j.str.2020.05.011) and [SimRNA](https://doi.org/10.1093/nar/gkv1479).

## Zinc

- Use the [final split](../experiments/zinc/study_splits.json) for the 580 training, 70 validation, 59 test and 32 holdout structures. The [original rosters](zinc/) precede deduplication and [MMseqs2](https://doi.org/10.1038/nbt.3988) exclusion at ≥30% identity and ≥50% coverage of either sequence.
- Download the listed mmCIF files from the [Protein Data Bank](https://www.rcsb.org/) to `zinc/pdb_structures/`. Place the [Metal3D assemblies and test set](https://doi.org/10.5281/zenodo.7015849) in `zinc/metal3d_assemblies_train/`, `zinc/metal3d_assemblies_val/` and `zinc/metal3d_testset/`. The [prediction grids](https://doi.org/10.5281/zenodo.7594085) are a separate download.
- The [zinc protocol](../experiments/zinc/README.md) distinguishes released models, local fits and published results. The three-residue subset follows [ZincSight](https://doi.org/10.1002/pro.70350).

## Protein–DNA docking

Use the [van Dijk–Bonvin benchmark](https://doi.org/10.1093/nar/gkn386) for [target structures](https://doi.org/10.5281/zenodo.10517524). The [FTDMP release](https://doi.org/10.5281/zenodo.12804208) supplies poses, ranks and reference annotations. The [published comparisons](docking/published.csv) are from [FTDMP](https://doi.org/10.1002/prot.26792). The [paired analysis](../experiments/docking/README.md) uses identical candidate pools for all methods.

## Topological controls

The edge filtration follows [persistent path homology](https://doi.org/10.1137/1.9781611975031.75) on [GLMY path complexes](https://doi.org/10.1007/s10958-020-04897-9). See also the [path persistence algorithm](https://doi.org/10.1007/s00454-022-00430-8). The alternative filtrations include [Vietoris–Rips](https://doi.org/10.1016/j.cag.2010.03.007), [Čech](https://doi.org/10.1007/s10711-013-9937-z), [alpha](https://doi.org/10.1145/174462.156635), [Dowker](https://doi.org/10.1007/s41468-018-0020-6) and [lower-star](https://doi.org/10.1017/9781009099950) constructions. The [zinc controls](../cspph/topological_controls.py) use four nearby N, O or S atoms and include a distance graph in place of alpha.
