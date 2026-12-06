PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS transactions (
 id INTEGER PRIMARY KEY, time TEXT NOT NULL, source TEXT NOT NULL,
 version TEXT NOT NULL, model TEXT NOT NULL, step INTEGER NOT NULL, type TEXT NOT NULL,
 amount REAL NOT NULL, oldbalanceOrg REAL, oldbalanceDest REAL,
 score REAL NOT NULL CHECK(score BETWEEN 0 AND 1), threshold REAL NOT NULL,
 predicted INTEGER NOT NULL, risk TEXT NOT NULL, action TEXT NOT NULL,
 known INTEGER CHECK(known IN (0,1)), outcome INTEGER CHECK(outcome IN (0,1)),
 status TEXT NOT NULL DEFAULT 'New', revision INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS tx_version_time ON transactions(version,time DESC);
CREATE INDEX IF NOT EXISTS tx_type ON transactions(version,type,time);
CREATE TABLE IF NOT EXISTS alerts (
 tx_id INTEGER PRIMARY KEY REFERENCES transactions(id), created TEXT NOT NULL,
 severity TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'Open'
);
CREATE INDEX IF NOT EXISTS alert_status ON alerts(status,created DESC);
CREATE TABLE IF NOT EXISTS notes (
 id INTEGER PRIMARY KEY, tx_id INTEGER NOT NULL REFERENCES transactions(id),
 time TEXT NOT NULL, status TEXT NOT NULL, body TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS note_tx ON notes(tx_id,id);
CREATE TABLE IF NOT EXISTS settings (version TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS seeds (version TEXT PRIMARY KEY);

