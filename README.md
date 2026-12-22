# GLMYgeo

**Spatially Constrained Persistent Path Homology for Biomolecular Structure Assessment**

GLMYgeo keeps the birth of each contact fixed and requires a common point of support for the contacts along a directed path. The [implementation](cspph/core.py) computes path births and persistence. The [3L0U example](experiments/features/README.md) starts from a PDB file and produces structure and vertex features.

## Reproduce the paper

Use Python 3.11 in a fresh environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python reproduce.py check
python reproduce.py tables
```

`check` tests the path calculations against explicit boundary spaces and checks the deposited predictions. `tables` rebuilds Tables 1–3 from per-model scores, zinc coordinates and pose ranks. It prints the tables and writes CSV files to `work/replay/tables/`. Both commands work without the large docking archive.

| Command | Analysis |
|---|---|
| `python reproduce.py geometry` | Directed diamonds, eight patch graphs, the 3L0U junction and the [molecular filtration](results/filtration/README.md) |
| `python reproduce.py rna` | Matched RNA fits, target-level comparisons and alternative references |
| `python reproduce.py zinc` | Site recovery, one-to-one matching and localization with fixed clusters |
| `python reproduce.py docking` | First acceptable poses, paired tests and shortlist sensitivity |

`python reproduce.py all` runs the checks, tables and four analyses from archived inputs. Use `--out DIRECTORY` to change the default output root, `work/replay/`. [Figure sources and rendering instructions](figures/README.md) are separate.

## Reading the tables

- **RNA.** Table 1 uses 17 features per filtration. The complete predictor in the supplement adds statistical potentials and consensus. The paired RNArank comparison covers the 15 CASP16 targets with complete external predictions.
- **Zinc.** The 86-site ZincSight subset is drawn from the 189-site Metal3D benchmark. The independent holdout also has 86 ions, in 32 different structures. Only the holdout uses one-to-one assignment in Table 2.
- **Docking.** In Table 3, `descriptors` is the direct model and `full` is the composite ranker. Their unbound Top-10 counts are 15 and 11 of 47. The released FTDMP order recovers 6 on the same poses.

## Refit the models

Follow the Linux instructions for [RNA](experiments/rna/README.md), [zinc](experiments/zinc/README.md) or [docking](experiments/docking/README.md). Use a fresh `CSW_WORK` directory and leave `CSW_CORRECTIONS` unset for these inputs. The 372 MB docking archive is tracked by Git LFS and needed only for refitting. To skip it when cloning, set `GIT_LFS_SKIP_SMUDGE=1` for the clone command.

The [data guide](data/README.md) lists the original sources and comparison methods. The RNA and docking refits use archived features, including the alternative topology tables. Coordinate extraction covers the GLMYgeo descriptors. Earlier files use the name CS-PPH for this representation.

The cluster fits used Python 3.11.5, NumPy 1.24.3, SciPy 1.11.1, pandas 2.0.3, PyArrow 11.0.0, scikit-learn 1.3.0, LightGBM 4.7.0, gemmi 0.7.1, Numba 0.57.1 and Biopython 1.88. PyMOL and MATLAB are separate figure tools. Model fits may differ across numerical libraries.
