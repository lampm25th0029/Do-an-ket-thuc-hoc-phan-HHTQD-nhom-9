# -*- coding: utf-8 -*-
import pandas as pd
from . import config as C


def load_catalog(path: str = C.CATALOG_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    numeric = ["calories", "protein", "fat", "carbohydrates", "fiber", "cholesterol", "price_vnd_per_100g"]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df.reset_index(drop=True)
