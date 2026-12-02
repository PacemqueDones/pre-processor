from .folds import make_folds
from .loader import load_config, load_dataframe
from .preparation import (
    clean_dataframe,
    separate_X_y_S,
)
from .transformer import transform_X_fold


def prepare_folds(dataset_name: str):
    """
    Ordem completa do trabalho:

    1. carrega YAML e CSV;
    2. limpa, cria colunas e mapeia valores;
    3. separa X, y e S;
    4. cria os folds;
    5. ajusta one-hot e scaler no treino de cada fold;
    6. entrega treino, validação e teste.
    """
    config = load_config(dataset_name)
    df = load_dataframe(config)

    df = clean_dataframe(df, config)
    X, y, S = separate_X_y_S(df, config)

    for (
        fold_number,
        train_idx,
        validation_idx,
        test_idx,
    ) in make_folds(y, S, config):

        # Os mesmos índices recortam X, y e S.
        X_train_raw = slice_rows(X, train_idx)
        X_validation_raw = slice_rows(
            X,
            validation_idx,
        )
        X_test_raw = slice_rows(X, test_idx)

        y_train = slice_rows(y, train_idx)
        y_validation = slice_rows(
            y,
            validation_idx,
        )
        y_test = slice_rows(y, test_idx)

        S_train = slice_rows(S, train_idx)
        S_validation = slice_rows(
            S,
            validation_idx,
        )
        S_test = slice_rows(S, test_idx)

        (
            X_train,
            X_validation,
            X_test,
            preprocessor,
        ) = transform_X_fold(
            X_train_raw,
            X_validation_raw,
            X_test_raw,
            config,
        )

        yield {
            "fold": fold_number,

            "X_train": X_train,
            "X_validation": X_validation,
            "X_test": X_test,

            "y_train": y_train,
            "y_validation": y_validation,
            "y_test": y_test,

            "S_train": S_train,
            "S_validation": S_validation,
            "S_test": S_test,

            "train_idx": train_idx,
            "validation_idx": validation_idx,
            "test_idx": test_idx,

            "preprocessor": preprocessor,
        }


def slice_rows(data, indices):
    return (
        data.iloc[indices]
        .copy()
        .reset_index(drop=True)
    )
