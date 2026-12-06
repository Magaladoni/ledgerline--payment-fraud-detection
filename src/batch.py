"""Bounded CSV handling with explicit per-row validation outcomes."""
import io
import numpy as np
import pandas as pd

from .engine import predict, validate_request
from .features import INPUTS
from . import monitor
from time import perf_counter

MAX_ROWS=10000


def score_csv(content: bytes, version: str, s: dict) -> pd.DataFrame:
    """Return one output record per input row, including a reason for each rejection."""
    if len(content)>8*1024*1024:
        raise ValueError("Maximum file size is 8 MiB")
    outputs=[]
    total=0
    for chunk in pd.read_csv(io.BytesIO(content),chunksize=256,encoding="utf-8-sig",keep_default_na=False):
        total+=len(chunk)
        if total>MAX_ROWS:
            raise ValueError("Maximum 10,000 rows per upload")
        x,errors=validate_request(chunk,version)
        good=errors.eq("")
        out=x.assign(row=np.arange(total-len(chunk)+1,total+1),error=errors)
        if good.any():
            scored,_=predict(x[good],version,s["model"],s["threshold"],s["review"],s["high"])
            out=out.join(scored.drop(columns=INPUTS))
        if (~good).any():
            monitor.record("validation",perf_counter(),int((~good).sum()),ValueError("Rejected batch records"))
        outputs.append(out)
    if not total:
        raise ValueError("CSV contains no data rows")
    return pd.concat(outputs,ignore_index=True)


def export_csv(frame: pd.DataFrame) -> bytes:
    # Text cells that spreadsheets interpret as instructions are explicitly quoted as text.
    out=frame.copy()
    for col in out.select_dtypes(include=["object","string"]):
        out[col]=out[col].map(lambda v:"'"+v if isinstance(v,str) and v.lstrip().startswith(("=","+","-","@")) else v)
    return out.to_csv(index=False).encode("utf-8-sig")

