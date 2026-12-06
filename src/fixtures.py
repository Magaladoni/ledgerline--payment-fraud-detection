"""Small synthetic fixtures independent of PaySim. No estimator is fitted."""
import numpy as np
import pandas as pd

from .features import TYPES


def transactions(n=600, seed=27):
    rng = np.random.default_rng(seed)
    kind = rng.choice(TYPES,n,p=[.43,.14,.24,.03,.16])
    balance = rng.lognormal(9.6,1.5,n).round(2)
    amount = rng.lognormal(7.5,1.5,n).round(2)
    suspicious = rng.random(n)<.055
    amount[suspicious] = balance[suspicious]
    kind[suspicious] = rng.choice(["TRANSFER","CASH_OUT"],suspicious.sum())
    dest = rng.lognormal(9,1.9,n).round(2)
    dest[rng.random(n)<.27] = 0
    label = (suspicious & (rng.random(n)>.14)) | (rng.random(n)<.007)
    return pd.DataFrame(dict(step=rng.integers(1,721,n),type=kind,amount=amount,
        oldbalanceOrg=balance,oldbalanceDest=dest,isFraud=label.astype(int)))


def terms(x):
    return pd.DataFrame({
        "Transfer or cash-out":x.type.isin(["TRANSFER","CASH_OUT"]).astype(float)*1.1,
        "Full origin balance requested":((x.oldbalanceOrg>0)&((x.amount-x.oldbalanceOrg).abs()<=.01)).astype(float)*3.2,
        "Large requested amount":np.log1p(x.amount).clip(0,15)*.13,
        "Empty destination balance":x.oldbalanceDest.eq(0).astype(float)*.38,
    },index=x.index)


def scores(x):
    return 1/(1+np.exp(-(-4.4+terms(x).sum(axis=1).to_numpy())))

