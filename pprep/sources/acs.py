from pathlib import Path

import numpy as np
from folktables import ACSDataSource, adult_filter


FEATURES = [
    "AGEP",
    "COW",
    "SCHL",
    "MAR",
    "OCCP",
    "POBP",
    "RELP",
    "WKHP",
    "SEX",
    "RAC1P",
]


def load_raw_acs():
    data_source = ACSDataSource(
        survey_year="2018",
        horizon="1-Year",
        survey="person",
    )

    data = data_source.get_data(
        download=True,
    )

    return adult_filter(data)


def build_acs_income2(df):
    data = df[FEATURES].copy()

    data["target"] = (
        df["PINCP"] > 50000
    ).astype(int)

    return data


def build_acs_income5(df):
    data = df[FEATURES].copy()

    income = df["PINCP"].to_numpy()

    thresholds = np.quantile(
        income,
        [0.2, 0.4, 0.6, 0.8],
    )

    data["target"] = np.digitize(
        income,
        thresholds,
        right=False,
    )

    data["RAC1P"] = data["RAC1P"].replace(
        {
            3.0: 3,
            4.0: 3,
            5.0: 3,
            6.0: 4,
            7.0: 4,
            8.0: 5,
            9.0: 5,
        }
    )

    return data


if __name__ == "__main__":
    datasets_dir = (
        Path(__file__).resolve().parents[1]
        / "datasets"
    )

    raw = load_raw_acs()

    income2 = build_acs_income2(raw)
    income5 = build_acs_income5(raw)

    income2.to_csv(
        datasets_dir / "acs_income2.csv",
        index=False,
    )

    income5.to_csv(
        datasets_dir / "acs_income5.csv",
        index=False,
    )