import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)


def transform_X_fold(
    X_train: pd.DataFrame,
    X_validation: pd.DataFrame,
    X_test: pd.DataFrame,
    config: dict,
):
    """
    Ajusta encoder e scaler apenas em X_train.
    As demais colunas numéricas passam sem transformação.
    """
    scale_columns = config["features"].get(
        "scale", []
    )
    one_hot_columns = config["features"].get(
        "one_hot", []
    )

    validate_feature_columns(
        X_train,
        scale_columns,
        one_hot_columns,
    )

    transformers = []

    if scale_columns:
        transformers.append(
            (
                "scale",
                StandardScaler(),
                scale_columns,
            )
        )

    if one_hot_columns:
        transformers.append(
            (
                "one_hot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                one_hot_columns,
            )
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="passthrough",
        verbose_feature_names_out=False,
    )

    preprocessor.fit(X_train)

    feature_names = (
        preprocessor
        .get_feature_names_out()
        .tolist()
    )

    X_train_processed = to_dataframe(
        preprocessor.transform(X_train),
        feature_names,
    )
    X_validation_processed = to_dataframe(
        preprocessor.transform(X_validation),
        feature_names,
    )
    X_test_processed = to_dataframe(
        preprocessor.transform(X_test),
        feature_names,
    )

    return (
        X_train_processed,
        X_validation_processed,
        X_test_processed,
        preprocessor,
    )


def validate_feature_columns(
    X: pd.DataFrame,
    scale_columns: list,
    one_hot_columns: list,
):
    duplicated = set(scale_columns) & set(one_hot_columns)
    if duplicated:
        raise ValueError(
            "Colunas declaradas simultaneamente em "
            f"'scale' e 'one_hot': {sorted(duplicated)}"
        )

    configured = [
        *scale_columns,
        *one_hot_columns,
    ]
    missing = [
        column for column in configured
        if column not in X.columns
    ]

    if missing:
        raise ValueError(
            f"Features declaradas que não existem: {missing}"
        )

    remaining = X.drop(
        columns=configured,
        errors="ignore",
    )

    non_numeric = remaining.select_dtypes(
        exclude="number"
    ).columns.tolist()

    if non_numeric:
        raise ValueError(
            "Estas colunas são categóricas, mas não foram "
            f"declaradas em features.one_hot: {non_numeric}"
        )


def to_dataframe(values, columns):
    return pd.DataFrame(
        values,
        columns=columns,
    ).astype("float32")
