import numpy as np
import pandas as pd
from sklearn.model_selection import (
    StratifiedKFold,
    train_test_split,
)


def make_folds(y: pd.Series, S: pd.DataFrame, config: dict):
    """
    Cada fold possui:
    - treino;
    - validação retirada apenas do treino externo;
    - teste representado pelo fold externo.
    """
    fold_config = config["folds"]

    n_splits = int(fold_config["n_splits"])
    validation_size = float(
        fold_config["validation_size"]
    )
    random_state = int(
        fold_config.get("random_state", 31)
    )

    indices = np.arange(len(y))

    # Estratificação pela combinação dos atributos sensíveis.
    strata = (
        S.astype(str)
        .agg("_".join, axis=1)
    )

    counts = strata.value_counts()

    if counts.min() < n_splits:
        rare_strata = counts[counts < n_splits]

        raise ValueError(
            "Algumas combinações de atributos sensíveis "
            f"possuem menos de {n_splits} observações:\n"
            f"{rare_strata}"
        )

    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    for fold_number, (
        train_validation_idx,
        test_idx,
    ) in enumerate(
        splitter.split(indices, strata),
        start=1,
    ):
        train_idx, validation_idx = train_test_split(
            train_validation_idx,
            test_size=validation_size,
            shuffle=True,
            random_state=random_state + fold_number,
            stratify=strata.iloc[train_validation_idx],
        )

        yield (
            fold_number,
            np.asarray(train_idx),
            np.asarray(validation_idx),
            np.asarray(test_idx),
        )
