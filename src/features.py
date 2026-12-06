"""Authorization-time inputs shared verbatim with the cloud notebook."""
import numpy as np
import pandas as pd

TYPES = ("PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN")
MONEY = ["amount", "oldbalanceOrg", "oldbalanceDest"]
INPUTS = ["step", "type", *MONEY]
LIMIT = 1e12


def validate(frame):
    """Return normalized inputs and a row-level error string, preserving order."""
    missing = set(INPUTS) - set(frame.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    x = frame[INPUTS].copy()
    errors = pd.Series("", index=x.index, dtype=str)
    x["type"] = x["type"].astype("string").str.strip().str.upper()
    errors.loc[~x.type.isin(TYPES)] = "Unknown transaction type"
    for name in ["step", *MONEY]:
        x[name] = pd.to_numeric(x[name], errors="coerce").astype(float)
        lo, hi = (1, 1000000) if name == "step" else (0, LIMIT)
        bad = ~x[name].between(lo, hi) | ~np.isfinite(x[name])
        if name == "step":
            bad |= x[name].mod(1).ne(0)
        errors.loc[bad] = "Invalid " + name
    return x, errors


def engineer(frame):
    """Compute a fixed ordered numeric representation before fitted transforms."""
    x = frame
    hour = (x.step - 1) % 24
    f = pd.DataFrame(index=x.index)
    for name in MONEY:
        f["log_" + name] = np.log1p(x[name])
    f["origin_fraction"] = (x.amount / (x.oldbalanceOrg + 1)).clip(0, 10)
    f["empties_origin"] = ((x.oldbalanceOrg > 0) &
                            ((x.oldbalanceOrg - x.amount).abs() <= 0.01)).astype(float)
    f["destination_empty"] = x.oldbalanceDest.eq(0).astype(float)
    f["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    for kind in TYPES:
        f["type_" + kind] = x.type.eq(kind).astype(float)
    return f.astype("float32")

