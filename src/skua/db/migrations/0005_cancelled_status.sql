-- 0005_cancelled_status: adds terminal image status 'cancelled' (user-initiated,
-- cooperative cancellation -- see db/states.py TRANSITIONS).
--
-- Unlike 0002-0004 (plain `ALTER TABLE ... ADD COLUMN`), this one changes the
-- `images.status` CHECK constraint itself, and SQLite has no `ALTER TABLE ... ALTER
-- COLUMN` / `DROP CONSTRAINT` -- a CHECK can only be changed by rebuilding the table.
-- This follows SQLite's documented 12-step "Making Other Kinds Of Table Schema
-- Changes" procedure. The `PRAGMA foreign_keys=OFF` step is handled by
-- `run_migrations` (engine.py), which toggles it OUTSIDE the migration transaction
-- (the pragma is a no-op once a transaction is open). It is REQUIRED, not optional:
-- with FK=ON, `DROP TABLE images` fires `ON DELETE CASCADE` on referencing tables
-- (`qc_results`, `image_events`) and silently deletes their rows -- empirically
-- reproduced. `run_migrations` also runs `PRAGMA foreign_key_check` before commit
-- as a safety net.
--
-- Column list, defaults, and every other CHECK are copied verbatim from schema.sql
-- (which already reflects 0002 claim_token, 0003 favorite, 0004 excluded) -- only the
-- status CHECK gains 'cancelled'. Indexes are dropped along with the table and
-- recreated with their original names afterward.

CREATE TABLE images_new (
  id               TEXT PRIMARY KEY,
  batch_id         TEXT NOT NULL REFERENCES batches(id) ON DELETE CASCADE,
  seq              INTEGER NOT NULL,
  parent_image_id  TEXT REFERENCES images_new(id),
  status           TEXT NOT NULL CHECK (status IN (
                     'planned','generating','generated','gen_failed',
                     'qc_auto_pass','qc_auto_fail',
                     'qc_pass','qc_fix','qc_reject','exported','published','cancelled')),
  character        TEXT NOT NULL,
  style            TEXT,
  content_grade    TEXT NOT NULL DEFAULT 'general'
                     CHECK (content_grade IN ('general','premium')),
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
  prompt_id        TEXT,
  file_key         TEXT,
  file_bytes       INTEGER,
  sha256           TEXT,
  phash            TEXT,
  export_key       TEXT,
  qc_score         INTEGER CHECK (qc_score IS NULL OR qc_score BETWEEN 1 AND 5),
  qc_auto_json     TEXT CHECK (qc_auto_json IS NULL OR json_valid(qc_auto_json)),
  qc_note          TEXT,
  error            TEXT,
  attempts         INTEGER NOT NULL DEFAULT 0,
  lease_expires_at TEXT,
  claim_token      TEXT,
  favorite         INTEGER NOT NULL DEFAULT 0,
  excluded         INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
  generated_at TEXT, qc_auto_at TEXT, reviewed_at TEXT, exported_at TEXT,
  UNIQUE (batch_id, seq)
);

INSERT INTO images_new (
  id, batch_id, seq, parent_image_id, status, character, style, content_grade,
  model, lora_json, prompt, negative_prompt, vars_json, seed, cfg, steps, sampler,
  scheduler, width, height, prompt_id, file_key, file_bytes, sha256, phash,
  export_key, qc_score, qc_auto_json, qc_note, error, attempts, lease_expires_at,
  claim_token, favorite, excluded, created_at, updated_at, generated_at, qc_auto_at,
  reviewed_at, exported_at
)
SELECT
  id, batch_id, seq, parent_image_id, status, character, style, content_grade,
  model, lora_json, prompt, negative_prompt, vars_json, seed, cfg, steps, sampler,
  scheduler, width, height, prompt_id, file_key, file_bytes, sha256, phash,
  export_key, qc_score, qc_auto_json, qc_note, error, attempts, lease_expires_at,
  claim_token, favorite, excluded, created_at, updated_at, generated_at, qc_auto_at,
  reviewed_at, exported_at
FROM images;

DROP TABLE images;

ALTER TABLE images_new RENAME TO images;

CREATE INDEX idx_images_status          ON images(status);
CREATE INDEX idx_images_batch_status    ON images(batch_id, status);
CREATE INDEX idx_images_char_created    ON images(character, created_at);
CREATE INDEX idx_images_phash           ON images(phash);
CREATE UNIQUE INDEX uq_images_sha256    ON images(sha256) WHERE sha256 IS NOT NULL;
