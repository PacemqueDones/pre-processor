import pandas as pd


def clean_dataframe(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Executa apenas operações que não dependem do fold."""
    df = df.copy()
    cleaning = config.get("cleaning", {})

    # 1. Limpa espaços em textos.
    if cleaning.get("strip_strings", True):
        text_columns = df.select_dtypes(
            include=["object", "string"]
        ).columns

        for column in text_columns:
            df[column] = df[column].astype("string").str.strip()

    # 2. Marca valores ausentes.
    missing_values = cleaning.get("missing_values", [])
    if missing_values:
        df = df.replace(missing_values, pd.NA)

    # 3. Cria novas colunas.
    df = apply_feature_engineering(
        df,
        config.get("feature_engineering", []),
    )

    # 4. Remove colunas que não serão utilizadas.
    drop_columns = cleaning.get("drop_columns", [])
    missing_columns = [
        column for column in drop_columns
        if column not in df.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Colunas para remoção não encontradas: {missing_columns}"
        )

    if drop_columns:
        df = df.drop(columns=drop_columns)

    # 5. Aplica os mapeamentos declarados no YAML.
    df = apply_mappings(df, config)

    # 6. Remove linhas incompletas.
    if cleaning.get("drop_missing_rows", True):
        df = df.dropna()

    return df.reset_index(drop=True)


def apply_feature_engineering(
    df: pd.DataFrame,
    steps: list,
) -> pd.DataFrame:
    """Executa, em ordem, as operações declaradas no YAML."""
    df = df.copy()

    for step in steps:
        source = step["source"]
        new_column = step["new_column"]
        operation = step["operation"]
        value = step["value"]

        if source not in df.columns:
            raise ValueError(
                f"A coluna de origem '{source}' não existe."
            )

        if operation == "equal":
            result = df[source] == value
        elif operation == "not_equal":
            result = df[source] != value
        elif operation == "greater":
            result = df[source] > value
        elif operation == "greater_equal":
            result = df[source] >= value
        elif operation == "less":
            result = df[source] < value
        elif operation == "less_equal":
            result = df[source] <= value
        else:
            raise ValueError(
                f"Operação não suportada: {operation}"
            )

        df[new_column] = result.astype(int)

    return df


def apply_mappings(
    df: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:
    df = df.copy()
    mappings = config.get("mappings", {})

    target = config["target"]
    target_mapping = mappings.get("target")
    if target_mapping:
        df[target] = map_column(
            df[target],
            target_mapping,
            target,
        )

    for column, mapping in mappings.get(
        "sensitive", {}
    ).items():
        df[column] = map_column(
            df[column],
            mapping,
            column,
        )

    for column, mapping in mappings.get(
        "features", {}
    ).items():
        df[column] = map_column(
            df[column],
            mapping,
            column,
        )

    return df


def map_column(
    series: pd.Series,
    mapping: dict,
    column_name: str,
) -> pd.Series:
    """Mapeia uma coluna e informa valores esquecidos no YAML."""
    mapped = series.map(mapping)
    unknown = series.notna() & mapped.isna()

    if unknown.any():
        values = (
            series.loc[unknown]
            .drop_duplicates()
            .tolist()
        )
        raise ValueError(
            f"Valores sem mapeamento em '{column_name}': "
            f"{values}"
        )

    return mapped


def separate_X_y_S(
    df: pd.DataFrame,
    config: dict,
):
    """Cria X, y e S mantendo exatamente o mesmo índice."""
    target = config["target"]
    sensitive_columns = config.get("sensitive", [])

    required_columns = [target, *sensitive_columns]
    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Colunas obrigatórias ausentes: {missing_columns}"
        )

    y = df[target].copy()
    S = df[sensitive_columns].copy()

    columns_removed_from_X = [target]

    if config.get("remove_sensitive_from_X", True):
        columns_removed_from_X.extend(sensitive_columns)

    X = df.drop(columns=columns_removed_from_X).copy()

    return X, y, S
