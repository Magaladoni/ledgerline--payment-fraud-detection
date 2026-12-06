"""Short transactions, parameterized SQL and version-scoped monitoring data."""
from contextlib import closing
from datetime import datetime,timedelta,timezone
import json
import re
import sqlite3
from time import perf_counter

import pandas as pd

from . import engine, fixtures, monitor
from .config import DB, DEFAULTS, MODELS, ROOT

TX_COLUMNS = ["time","source","version","model","step","type","amount","oldbalanceOrg","oldbalanceDest",
              "score","threshold","predicted","risk","action","known"]
INSERT = "INSERT INTO transactions ("+",".join(TX_COLUMNS)+") VALUES ("+",".join("?" for _ in TX_COLUMNS)+")"


def connect() -> sqlite3.Connection:
    db = sqlite3.connect(DB,timeout=8)
    db.execute("PRAGMA foreign_keys=ON")
    return db


def query(sql,args=()):
    start=perf_counter()
    try:
        with closing(connect()) as db:
            result=pd.read_sql_query(sql,db,params=tuple(args))
    except Exception as exc:
        monitor.record("query",start,error=exc)
        raise
    monitor.record("query",start)
    return result


def initialize() -> None:
    DB.parent.mkdir(parents=True,exist_ok=True)
    with closing(connect()) as db:
        db.executescript((ROOT/"src/schema.sql").read_text())
        if any(col[1]=="oldbalanceOrg" and col[3] for col in db.execute("PRAGMA table_info(transactions)")):
            _allow_missing_balances(db)


def _allow_missing_balances(db):
    """SQLite table rebuild, preserving all rows, keys, indexes and triggers atomically."""
    db.execute("PRAGMA foreign_keys=OFF")
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            sql=db.execute("SELECT sql FROM sqlite_schema WHERE type='table' AND name='transactions'").fetchone()[0]
            columns=sql[sql.index("("):]
            columns,changes=re.subn(r"\b(oldbalance(?:Org|Dest)\s+REAL)\s+NOT\s+NULL\b",r"\1",columns,flags=re.I)
            if changes==0:
                return  # Another connection completed the migration.
            if changes!=2:
                raise ValueError("Unexpected ledger balance schema")
            related=db.execute("SELECT sql FROM sqlite_schema WHERE tbl_name='transactions' AND type IN ('index','trigger') AND sql IS NOT NULL").fetchall()
            db.execute("CREATE TABLE transactions_nullable "+columns)
            db.execute("INSERT INTO transactions_nullable SELECT * FROM transactions")
            db.execute("DROP TABLE transactions")
            db.execute("ALTER TABLE transactions_nullable RENAME TO transactions")
            for (statement,) in related:
                db.execute(statement)
            if db.execute("PRAGMA foreign_key_check").fetchone():
                raise ValueError("Ledger migration failed foreign-key verification")
    finally:
        db.execute("PRAGMA foreign_keys=ON")


def settings(version):
    rows=query("SELECT value FROM settings WHERE version=?",[version])
    manifest, report=engine.metadata(version)
    defaults=dict(DEFAULTS,model=manifest["best"])
    if report:
        defaults["threshold"]=report[manifest["best"]]["threshold"]
    return defaults if rows.empty else {**defaults,**json.loads(rows.iloc[0,0])}


def save_settings(version,values):
    with closing(connect()) as db, db:
        db.execute("INSERT INTO settings VALUES (?,?) ON CONFLICT(version) DO UPDATE SET value=excluded.value",
                   (version,json.dumps(values)))


def _insert(db,frame,version,name,threshold,source,alerts):
    ids=[]
    for row in frame.to_dict("records"):
        record={**row,"time":row.get("time",monitor.now()),"version":version,"model":name,
                "threshold":threshold,"source":source,"known":row.get("isFraud")}
        tx=db.execute(INSERT,[record[k] for k in TX_COLUMNS]).lastrowid
        if alerts and record["predicted"]:
            db.execute("INSERT INTO alerts(tx_id,created,severity) VALUES (?,?,?)",(tx,record["time"],record["risk"]))
        ids.append(tx)
    return ids


def store(frame: pd.DataFrame, version: str, name: str, threshold: float, source: str,
          alerts: bool = True) -> list[int]:
    """Commit scored decisions and their policy-generated alerts together."""
    with closing(connect()) as db, db:
        return _insert(db,frame,version,name,threshold,source,alerts)


def seed(version):
    if not query("SELECT 1 FROM seeds WHERE version=?",[version]).empty:
        return
    s=settings(version)
    if version=="fixture":
        data=fixtures.transactions()
        source="Fixture history"
    else:
        data=pd.read_csv(MODELS/version/"reference.csv")
        source="PaySim reference"
    data=data.sort_values("step").reset_index(drop=True)
    scored,_=engine.predict(data,version,s["model"],s["threshold"],s["review"],s["high"])
    # Relative display dates reconstruct the simulation timeline on first use.
    anchor=datetime.now(timezone.utc).replace(minute=0,second=0,microsecond=0)
    scored["time"]=[(anchor-timedelta(hours=int(data.step.max()-step))).isoformat(timespec="milliseconds") for step in data.step]
    scored["isFraud"]=data.isFraud
    with closing(connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("INSERT OR IGNORE INTO seeds VALUES (?)",(version,)).rowcount:
            _insert(db,scored,version,s["model"],s["threshold"],source,s["alerts"])


def review(tx: int, revision: int, status: str, outcome: int | None, note: str) -> None:
    """Apply one revision-checked change and append its investigation history."""
    if status not in {"Flagged","Investigating","Reviewed","Closed"} or outcome not in (None,0,1):
        raise ValueError("Invalid investigation update")
    if len(note)>1500:
        raise ValueError("Note exceeds 1,500 characters")
    now=monitor.now()
    with closing(connect()) as db, db:
        changed=db.execute("UPDATE transactions SET status=?,outcome=?,revision=revision+1 WHERE id=? AND revision=?",
                           (status,outcome,tx,revision)).rowcount
        if not changed:
            raise ValueError("This record changed. Refresh it before saving.")
        if status in {"Flagged","Investigating"}:
            db.execute("INSERT OR IGNORE INTO alerts(tx_id,created,severity) SELECT id,?,risk FROM transactions WHERE id=?",(now,tx))
        alert_status={"Flagged":"Open","Investigating":"Investigating","Reviewed":"Reviewed","Closed":"Closed"}[status]
        db.execute("UPDATE alerts SET status=? WHERE tx_id=?",(alert_status,tx))
        db.execute("INSERT INTO notes(tx_id,time,status,body) VALUES (?,?,?,?)",(tx,now,status,
            (note.strip()+" | " if note.strip() else "")+"Outcome: "+{None:"Unknown",0:"Genuine",1:"Fraud"}[outcome]))


def where(version,start=None,end=None,kinds=None):
    clauses=["version=?"]
    args=[version]
    if start:
        clauses.append("time>=?")
        args.append(str(start))
    if end:
        clauses.append("time<?")
        args.append(str(end+timedelta(days=1)))
    if kinds is not None:
        clauses.append("type IN ("+",".join("?" for _ in kinds)+")" if kinds else "0")
        args.extend(kinds)
    return " WHERE "+" AND ".join(clauses),args

