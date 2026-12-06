"""Population Stability Index against a fixed reference sample."""
import numpy as np


def psi(reference, recent, categorical: bool = False) -> float | None:
    if min(len(reference),len(recent))<30:
        return None
    if categorical:
        keys=sorted(set(reference)|set(recent))
        a=np.array([(reference==k).sum() for k in keys])
        b=np.array([(recent==k).sum() for k in keys])
    else:
        cuts=np.unique(np.quantile(reference,np.arange(.1,1,.1)))
        bins=np.r_[-np.inf,cuts,np.inf]
        a=np.histogram(reference,bins)[0]
        b=np.histogram(recent,bins)[0]
    p=(a+.5)/(a.sum()+.5*len(a))
    q=(b+.5)/(b.sum()+.5*len(b))
    return float(((q-p)*np.log(q/p)).sum())

