from importlib import resources

import pandas as pd
import yaml


def load_config(dataset_name: str) -> dict:
    config_file = resources.files("pprep.configs").joinpath(
        f"{dataset_name}.yaml"
    )

    with config_file.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_dataframe(config: dict) -> pd.DataFrame:
    csv_name = config["dataset"]
    csv_file = resources.files("pprep.datasets").joinpath(
        f"{csv_name}.csv"
    )

    with csv_file.open("rb") as file:
        return pd.read_csv(file)
