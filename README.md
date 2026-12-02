# Pré-processamento simples por folds

Este pacote foi desenhado para um único fluxo:

1. carregar YAML e CSV;
2. limpar os dados;
3. executar engenharia de atributos;
4. aplicar mapeamentos fixos;
5. separar `X`, `y` e `S`;
6. criar folds estratificados;
7. ajustar one-hot e scaler apenas no treino;
8. transformar validação e teste.

## Uso

```python
from pprep import prepare_folds

for fold_data in prepare_folds("adult"):
    fold = fold_data["fold"]

    X_train = fold_data["X_train"]
    X_validation = fold_data["X_validation"]
    X_test = fold_data["X_test"]

    y_train = fold_data["y_train"]
    y_validation = fold_data["y_validation"]
    y_test = fold_data["y_test"]

    S_train = fold_data["S_train"]
    S_validation = fold_data["S_validation"]
    S_test = fold_data["S_test"]
```

## Regra do atributo sensível

`S` é separado antes da remoção dos atributos sensíveis de `X`.

```python
y = df[target]
S = df[sensitive_columns]
X = df.drop(columns=[target, *sensitive_columns])
```

Depois, os mesmos índices recortam os três objetos:

```python
X_train = X.iloc[train_idx]
y_train = y.iloc[train_idx]
S_train = S.iloc[train_idx]
```

Assim, o atributo sensível pode ficar fora do modelo e continuar
disponível para métricas, objetivos e pós-processamento.

## Regra do YAML

A ordem dos blocos do YAML é a ordem do código:

1. dataset;
2. target e atributos sensíveis;
3. cleaning;
4. feature_engineering;
5. mappings;
6. features;
7. folds.

Em `features`:

- `scale`: colunas ajustadas pelo `StandardScaler`;
- `one_hot`: colunas ajustadas pelo `OneHotEncoder`;
- todas as outras features devem ser numéricas e passam sem alteração.
