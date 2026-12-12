-- 0002_claim_token: ownership guard for the generate.runner crash-resume loop.
--
-- A row's `generating` claim is now tagged with a random token minted at claim time.
-- Every settle (generated / gen_failed / interrupted-release) must present that same
-- token as a WHERE-clause guard (Repo.transition(..., guard={"claim_token": ...})), so
-- a worker that was reclaimed by `pipeline doctor` (expired lease) and superseded by a
-- second claimant loses the race atomically instead of silently overwriting the second
-- claimant's work.
ALTER TABLE images ADD COLUMN claim_token TEXT;
