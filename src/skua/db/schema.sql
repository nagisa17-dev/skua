PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;
PRAGMA busy_timeout=5000; PRAGMA synchronous=NORMAL;

CREATE TABLE batches (
  id                TEXT PRIMARY KEY,
  name              TEXT NOT NULL,
  spec_path         TEXT,
  spec_json         TEXT NOT NULL CHECK (json_valid(spec_json)),   -- 유효 config 스냅샷 포함
  spec_hash         TEXT NOT NULL,                                  -- sha256(canonical spec) = 재실행 idempotency 키
  workflow_template TEXT NOT NULL,
  status            TEXT NOT NULL DEFAULT 'pending'
                      CHECK (status IN ('pending','running','completed','failed','cancelled')),
  planned_count     INTEGER NOT NULL DEFAULT 0,
  created_at        TEXT NOT NULL,
  updated_at        TEXT NOT NULL,
  completed_at      TEXT
);
CREATE UNIQUE INDEX uq_batches_spec_hash ON batches(spec_hash);

CREATE TABLE images (
  id               TEXT PRIMARY KEY,
  batch_id         TEXT NOT NULL REFERENCES batches(id) ON DELETE CASCADE,
  seq              INTEGER NOT NULL,                 -- batch 내 1-based 순번 (dedup 우선순위·파일명)
  parent_image_id  TEXT REFERENCES images(id),       -- qc_fix 재생성 계보
  status           TEXT NOT NULL CHECK (status IN (
                     'planned','generating','generated','gen_failed',
                     'qc_auto_pass','qc_auto_fail',
                     'qc_pass','qc_fix','qc_reject','exported','published','cancelled')),
  -- content metadata
  character        TEXT NOT NULL,
  style            TEXT,
  content_grade    TEXT NOT NULL DEFAULT 'general'
                     CHECK (content_grade IN ('general','premium')),   -- 원문 문서 어휘 준수
  -- generation params
  model            TEXT NOT NULL,
  lora_json        TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(lora_json)),
  prompt           TEXT NOT NULL,
  negative_prompt  TEXT NOT NULL DEFAULT '',
  vars_json        TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(vars_json)),
  seed             INTEGER NOT NULL,
  cfg              REAL NOT NULL,
  steps            INTEGER NOT NULL,
  sampler          TEXT NOT NULL,
  scheduler        TEXT,
  width            INTEGER NOT NULL,
  height           INTEGER NOT NULL,
  -- artifacts
  prompt_id        TEXT,            -- ComfyUI prompt_id (submit 직후 persist → crash resume)
  file_key         TEXT,            -- storage key (절대경로 저장 금지)
  file_bytes       INTEGER,
  sha256           TEXT,
  phash            TEXT,            -- 16 hex = 64bit
  export_key       TEXT,
  -- qc
  qc_score         INTEGER CHECK (qc_score IS NULL OR qc_score BETWEEN 1 AND 5),
  qc_auto_json     TEXT CHECK (qc_auto_json IS NULL OR json_valid(qc_auto_json)),
  qc_note          TEXT,
  error            TEXT,
  attempts         INTEGER NOT NULL DEFAULT 0,
  lease_expires_at TEXT,            -- 'generating' 좀비 회수용
  claim_token      TEXT,            -- 'generating' 소유권 guard (settle 시 재확인, 0002)
  -- Plain INTEGER, no CHECK: SQLite's ALTER TABLE ADD COLUMN can't cleanly add one on an
  -- existing table (0003) -- kept CHECK-less here too so this file and the migration
  -- describe the same table (drift-guard test). Set via Repo.set_favorite, never
  -- Repo.transition -- a human toggle, not a pipeline state (0003).
  favorite         INTEGER NOT NULL DEFAULT 0,
  -- The opposite mark to `favorite`, and mutually exclusive with it (Repo enforces that
  -- in one UPDATE; SQLite cannot add the CHECK after the fact -- 0004). Excluded images
  -- are dropped from every LoRA candidate pool.
  excluded         INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
  generated_at TEXT, qc_auto_at TEXT, reviewed_at TEXT, exported_at TEXT,
  UNIQUE (batch_id, seq)
);
CREATE INDEX idx_images_status          ON images(status);
CREATE INDEX idx_images_batch_status    ON images(batch_id, status);
CREATE INDEX idx_images_char_created    ON images(character, created_at);
CREATE INDEX idx_images_phash           ON images(phash);
CREATE UNIQUE INDEX uq_images_sha256    ON images(sha256) WHERE sha256 IS NOT NULL;

CREATE TABLE qc_results (
  id          TEXT PRIMARY KEY,
  image_id    TEXT NOT NULL REFERENCES images(id) ON DELETE CASCADE,
  run_id      TEXT NOT NULL,                    -- `qc auto` 1회 실행 단위
  check_name  TEXT NOT NULL,
  passed      INTEGER NOT NULL CHECK (passed IN (0,1)),
  severity    TEXT NOT NULL CHECK (severity IN ('fail','warn','info')),
  score       REAL, threshold REAL,             -- 원시 metric / 적용 임계값 (calibrate 사용)
  detail_json TEXT CHECK (detail_json IS NULL OR json_valid(detail_json)),
  duration_ms INTEGER,
  created_at  TEXT NOT NULL,
  UNIQUE (image_id, run_id, check_name)
);
CREATE INDEX idx_qc_image  ON qc_results(image_id, created_at);
CREATE INDEX idx_qc_check  ON qc_results(check_name, passed);

CREATE TABLE image_events (          -- 상태 전이 audit log (undo 근거)
  id TEXT PRIMARY KEY,
  image_id TEXT NOT NULL REFERENCES images(id) ON DELETE CASCADE,
  from_status TEXT, to_status TEXT NOT NULL,
  actor TEXT NOT NULL,               -- 'generate'|'qc.auto'|'qc.review'|'export'|'cli.admin'|'doctor'
  reason TEXT, created_at TEXT NOT NULL
);
CREATE INDEX idx_events_image ON image_events(image_id, created_at);

CREATE TABLE schema_migrations (version TEXT PRIMARY KEY, applied_at TEXT NOT NULL);
