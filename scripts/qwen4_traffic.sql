-- Run qwen4_solo.sql first on the timing trace; attach databases for the
-- same request with FETCH_SIZE as fetch_db and WRITE_SIZE as write_db.
.bail on
CREATE TEMP TABLE reads AS
SELECT dispatch_id AS id,kernel_name AS name,value AS kib FROM fetch_db.counters_collection
WHERE counter_name='FETCH_SIZE';
CREATE TEMP TABLE writes AS
SELECT dispatch_id AS id,kernel_name AS name,value AS kib FROM write_db.counters_collection
WHERE counter_name='WRITE_SIZE';
CREATE UNIQUE INDEX read_key ON reads(id);
CREATE UNIQUE INDEX write_key ON writes(id);
CREATE TEMP TABLE matched AS
SELECT s.*,r.kib AS fetch,w.kib AS written
FROM solo s JOIN reads r USING(id,name) JOIN writes w USING(id,name);
CREATE TEMP TABLE traffic_check(ok INTEGER NOT NULL CHECK(ok=1));
INSERT INTO traffic_check SELECT
  (SELECT count(*) FROM matched)=(SELECT count(*) FROM solo)
  AND (SELECT count(*) FROM reads)=(SELECT count(*) FROM raw)
  AND (SELECT count(*) FROM writes)=(SELECT count(*) FROM raw)
  AND NOT EXISTS(SELECT 1 FROM matched WHERE fetch IS NULL OR written IS NULL);

-- Keep raw counter MB. The 2x rate is a streaming calibration estimate
-- for this device/runtime only, not a memory-controller measurement.
WITH counts AS (
  SELECT width,count(*) AS n FROM solo WHERE instr(name,'qwen4_q6k_gemv_kernel<') GROUP BY width
)
SELECT width,family,n,round(sum(ns)/1e6/n,3) AS ms,
       round(sum(fetch)*0.001024/n,2) AS raw_fetch_mb,
       round(sum(written)*0.001024/n,2) AS raw_write_mb,
       round(2048.0*sum(fetch+written)/sum(ns),1) AS estimated_gbs
FROM matched JOIN counts USING(width)
WHERE family NOT IN ('draft/catch-up','commit','copy/fill')
GROUP BY width,family ORDER BY width,sum(ns) DESC;
