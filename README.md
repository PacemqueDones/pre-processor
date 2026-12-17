# Dataset preparation for fairness experiments

`pprep` loads tabular datasets, applies dataset-specific transformations and produces stratified training, validation and test folds. It is used by the [MOPFair experiments](https://github.com/PacemqueDones/fair-post-processing-experiments).

## Installation

Python 3.10 or later is required. From the root of this repository, install the package in an active virtual environment:

```bash
python -m pip install -e .
```

## Input datasets

Dataset files are not included in this repository. Place the CSV files under `pprep/datasets/`; the loader uses the dataset name specified in the YAML configuration as the filename.

| Configuration | Expected file | Source |
| --- | --- | --- |
| `adult` | `adult.csv` | [UCI Adult](https://doi.org/10.24432/C5XW20) |
| `compas` | `compas.csv` | [ProPublica COMPAS](https://github.com/propublica/compas-analysis/blob/master/compas-scores-two-years.csv) |
| `dutch` | `dutch.csv` | [Dutch CSV](https://github.com/tailequy/fairness_dataset/blob/main/experiments/data/dutch.csv) |
| `celeba` | `celeba.csv` | [CelebA attribute annotations](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) |
| `student_dropout` | `student_dropout.csv` | [UCI Student Dropout](https://doi.org/10.24432/C5MC89) |

The files must match the column names, encodings and separators expected by `pprep/configs/<dataset>.yaml`. Renaming the downloaded source is not always sufficient: in particular, Adult, COMPAS and CelebA may require conversion to the tabular format expected by the configurations. The exact conversion from source downloads to the experiment input files has not yet been documented or validated. Do not assume that a different preprocessing of the same source reproduces the paper. CelebA is subject to its provider's non-commercial research conditions.

## Generate folds

```python
from pprep import prepare_folds

for fold_data in prepare_folds("dutch"):
    print(fold_data["fold"])
    print(fold_data["X_train"].shape)
    print(fold_data["X_validation"].shape)
    print(fold_data["X_test"].shape)
    print(fold_data["y_train"].shape, fold_data["S_train"].shape)
```

Each fold contains `X_train`, `X_validation`, `X_test`, the corresponding `y_*` targets and `S_*` sensitive attributes, and a fold number. The configuration specifies the target, sensitive attributes, cleaning, mappings, feature transformations and split settings. The outer folds and the validation split are stratified by combinations of sensitive attributes. Encoders and scalers are fitted on the training portion of each fold.

Sensitive attributes are always returned in `S`; `remove_sensitive_from_X` determines whether they also remain in `X`. Check the dataset configuration rather than assuming they are removed. The `student_dropout` configuration uses a semicolon separator and derives `age_group` from age at enrollment.

For the article workflow, the experiments repository builds on these folds to generate base-model probabilities. Consult its README for the next stages and outstanding reproducibility limitations.
