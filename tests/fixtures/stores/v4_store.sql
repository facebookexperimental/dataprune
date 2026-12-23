-- Copyright (c) Meta Platforms, Inc. and affiliates.
--
-- This source code is licensed under the MIT license found in the
-- LICENSE file in the root directory of this source tree.

-- v4 store fixture: three proposals, two keeps (one expiring 2099-12-31), one rejection.
-- Made by the v4 API; recorded_at values fixed. Stamp lines last (executescript order).
BEGIN TRANSACTION;
CREATE TABLE column_presence (
  adapter TEXT NOT NULL,
  table_name TEXT NOT NULL,
  column_name TEXT NOT NULL,
  absent_since_run_id TEXT,
  PRIMARY KEY (adapter, table_name, column_name)
);
CREATE TABLE decision_events (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  recommendation_id TEXT NOT NULL REFERENCES recommendations(id),
  actor TEXT NOT NULL,
  recorded_at TEXT NOT NULL,
  action TEXT NOT NULL,
  reason TEXT,
  prev_state TEXT,
  new_state TEXT NOT NULL,
  expires_at TEXT,
  force INTEGER NOT NULL DEFAULT 0,
  request_id TEXT,
  request_hash TEXT,
  CHECK ((request_id IS NULL) = (request_hash IS NULL))
);
INSERT INTO "decision_events" VALUES(1,'rec_2ead38c49fc58cc9','system','2026-01-01T00:00:00+00:00','propose','proposed by scan run run1',NULL,'proposed',NULL,0,NULL,NULL);
INSERT INTO "decision_events" VALUES(2,'rec_344f55a02cb61d49','system','2026-01-01T00:00:00+00:00','propose','proposed by scan run run1',NULL,'proposed',NULL,0,NULL,NULL);
INSERT INTO "decision_events" VALUES(3,'rec_322596b514fdb9c5','system','2026-01-01T00:00:00+00:00','propose','proposed by scan run run1',NULL,'proposed',NULL,0,NULL,NULL);
INSERT INTO "decision_events" VALUES(4,'rec_2ead38c49fc58cc9','alice','2026-01-01T00:00:00+00:00','keep_alive','needed','proposed','rejected',NULL,0,NULL,NULL);
INSERT INTO "decision_events" VALUES(5,'rec_344f55a02cb61d49','alice','2026-01-01T00:00:00+00:00','keep_alive','quarter close','proposed','rejected','2099-12-31',0,NULL,NULL);
INSERT INTO "decision_events" VALUES(6,'rec_322596b514fdb9c5','alice','2026-01-01T00:00:00+00:00','reject','owner says keep','proposed','rejected',NULL,0,NULL,NULL);
CREATE TABLE recommendations (
  id TEXT PRIMARY KEY,
  adapter TEXT NOT NULL,
  table_name TEXT NOT NULL,
  column_name TEXT NOT NULL,
  schema_fingerprint TEXT NOT NULL,
  generation INTEGER NOT NULL DEFAULT 0,
  run_id TEXT NOT NULL,
  candidate_commit TEXT,
  created_at TEXT NOT NULL,
  last_seen_run_id TEXT,
  scan_verdict TEXT,
  scan_scheduled_source TEXT,
  scan_verdict_blockers TEXT,
  relation_name TEXT,
  source_digest TEXT,
  version INTEGER NOT NULL DEFAULT 0,
  UNIQUE (adapter, table_name, column_name, schema_fingerprint, generation)
);
INSERT INTO "recommendations" VALUES('rec_2ead38c49fc58cc9','duckdb','t','a','fp',0,'run1',NULL,'2026-12-14T12:28:14.790377+00:00','run1',NULL,NULL,NULL,NULL,NULL,2);
INSERT INTO "recommendations" VALUES('rec_344f55a02cb61d49','duckdb','t','b','fp',0,'run1',NULL,'2026-12-14T12:28:14.823005+00:00','run1',NULL,NULL,NULL,NULL,NULL,2);
INSERT INTO "recommendations" VALUES('rec_322596b514fdb9c5','duckdb','t','c','fp',0,'run1',NULL,'2026-12-14T12:28:14.854823+00:00','run1',NULL,NULL,NULL,NULL,NULL,2);
CREATE TABLE recommendations_refreshed (
  run_id TEXT NOT NULL,
  adapter TEXT NOT NULL,
  table_name TEXT NOT NULL,
  run_seq INTEGER NOT NULL,
  recorded_at TEXT NOT NULL,
  PRIMARY KEY (run_id, adapter, table_name)
);
CREATE TABLE run_steps (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_seq INTEGER NOT NULL REFERENCES scan_runs(seq),
  step TEXT NOT NULL CHECK (step IN ('evidence', 'recommendations')),
  status TEXT NOT NULL CHECK (status IN ('saved', 'skipped', 'failed', 'superseded')),
  recorded_at TEXT NOT NULL,
  error TEXT
);
CREATE TABLE scan_evidence (
  adapter TEXT NOT NULL,
  table_name TEXT NOT NULL,
  run_seq INTEGER NOT NULL,
  evidence_version INTEGER NOT NULL,
  evidence_gzip BLOB NOT NULL,
  PRIMARY KEY (adapter, table_name)
);
CREATE TABLE scan_runs (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT NOT NULL,
  adapter TEXT NOT NULL,
  table_name TEXT NOT NULL,
  attempt INTEGER NOT NULL CHECK (attempt >= 1),
  recorded_at TEXT NOT NULL,
  record_version INTEGER NOT NULL,
  dataprune_version TEXT,
  evidence_fingerprint TEXT,
  outcome TEXT NOT NULL,
  error TEXT,
  failed_stage TEXT,
  notify_error TEXT,
  data_source_failure_count INTEGER NOT NULL DEFAULT 0,
  total_columns INTEGER,
  prunable_count INTEGER,
  needs_review_count INTEGER,
  record_gzip BLOB NOT NULL,
  UNIQUE (run_id, adapter, table_name, attempt)
);
CREATE TABLE store_meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
CREATE TABLE unevaluated_acknowledgements (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  guard TEXT NOT NULL,
  reason TEXT NOT NULL,
  actor TEXT NOT NULL,
  recorded_at TEXT NOT NULL,
  run_id TEXT NOT NULL,
  adapter TEXT NOT NULL,
  table_name TEXT NOT NULL,
  columns_json TEXT NOT NULL,
  max_decision_seq INTEGER
);
CREATE INDEX idx_rec_lookup
  ON recommendations (adapter, table_name, column_name, generation DESC);
CREATE INDEX idx_events_rec
  ON decision_events (recommendation_id, seq);
CREATE UNIQUE INDEX idx_events_request
  ON decision_events (request_id) WHERE request_id IS NOT NULL;
CREATE INDEX idx_scan_runs_table ON scan_runs (table_name, adapter, seq);
CREATE INDEX idx_scan_runs_run ON scan_runs (run_id);
CREATE INDEX idx_run_steps_run ON run_steps (run_seq, step, id);
CREATE INDEX idx_recommendations_refreshed_table
  ON recommendations_refreshed (adapter, table_name, run_seq);
DELETE FROM "sqlite_sequence";
INSERT INTO "sqlite_sequence" VALUES('decision_events',6);
COMMIT;
PRAGMA application_id = 1146114638;
PRAGMA user_version = 4;
