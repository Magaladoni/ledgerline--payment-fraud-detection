"""Bounded process-local telemetry and rotating JSON error logs."""
import json
import logging
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from threading import Lock
from time import monotonic, perf_counter

import psutil

from .config import LOGS

START = monotonic()
LOCK = Lock()
EVENTS = deque(maxlen=2000)
SAMPLES = deque(maxlen=240)
TOTAL = Counter()
DURATION = defaultdict(float)
PROCESS = psutil.Process()
LOGS.mkdir(exist_ok=True)
logger = logging.getLogger("payment.operations")
if not logger.handlers:
    handler = RotatingFileHandler(LOGS/"operations.jsonl",maxBytes=400000,backupCount=2,encoding="utf-8")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def record(kind, start, count=1, error=None):
    ms = (perf_counter()-start)*1000
    event = dict(time=now(),kind=kind,ms=ms,rows=count,ok=error is None)
    with LOCK:
        EVENTS.append(event)
        TOTAL[kind if error is None else kind+"_failed"] += count
        DURATION[kind] += ms
    if error:
        logger.error(json.dumps({**event,"error":type(error).__name__,"message":str(error)[:240]}))
    elif kind in {"model_load","prediction"}:
        logger.info(json.dumps(event))
    return ms


def sample():
    with LOCK:
        if not SAMPLES or monotonic()-SAMPLES[-1][0]>=1:
            s = dict(time=now(),cpu=psutil.cpu_percent(interval=.05),ram=psutil.virtual_memory().percent,
                     process_mb=PROCESS.memory_info().rss/1048576)
            SAMPLES.append((monotonic(),s))
        return list(EVENTS),[v for _,v in SAMPLES],dict(TOTAL),dict(DURATION)


def error_tail():
    path = LOGS/"operations.jsonl"
    if not path.exists():
        return []
    with path.open("rb") as f:
        f.seek(max(0,path.stat().st_size-64000))
        lines = f.readlines()
    found = []
    for line in lines:
        try:
            item = json.loads(line)
            if not item["ok"]:
                found.append(item)
        except (ValueError,KeyError):
            continue
    return found[-20:]

