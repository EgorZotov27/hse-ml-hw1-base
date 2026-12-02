import numpy as np
import pandas as pd

TARGET = "selling_price"
NUM = ["year", "km_driven", "mileage", "engine", "max_power", "seats"]
CAT = ["fuel", "seller_type", "transmission", "owner", "seats"]
PRO_NUM = NUM + ["torque", "max_torque_rpm"]

def clean(frame, pro=False):
    result = frame.copy()
    for col in ("mileage", "engine", "max_power"):
        result[col] = pd.to_numeric(
            result[col].astype("string").str.extract(r"(^\s*\d+(?:\.\d+)?)", expand=False),
            errors="coerce",
        ).astype(float)
    if not pro:
        return result.drop(columns="torque", errors="ignore")
    text = result["torque"].astype("string").str.lower().str.replace(",", "")
    sides = text.str.split(r"@|\bat\b|/", n=1, expand=True).reindex(columns=[0, 1])
    torque = pd.to_numeric(sides[0].str.extract(r"(\d+(?:\.\d+)?)", expand=False), errors="coerce")
    result["torque"] = torque.mul(np.where(text.str.contains(r"kg[fm]|kg\s*m", na=False), 9.80665, 1)).astype(float)
    result["max_torque_rpm"] = sides[1].astype("string").str.findall(r"\d+(?:\.\d+)?").map(
        lambda values: max(map(float, values)) if isinstance(values, list) and values else np.nan
    )
    return result

def category_frame(frame, pro=False, engineered=False):
    z = clean(frame, pro)
    if pro:
        z["name"] = z["name"].astype("string").str.split().str[0].astype(object)
    if engineered:
        z["power_per_litre"] = 1000 * z["max_power"] / z["engine"].replace(0, np.nan)
        z["year_squared"] = (z["year"] - 2000) ** 2
        z["log_km"] = np.log1p(z["km_driven"].where(z["km_driven"] >= 0))
    return z
