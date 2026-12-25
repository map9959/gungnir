-- SQLite on a rocprofv3 gungnir-verify-width trace. Attach a separate
-- FETCH_SIZE pass of the same replay as fetch_db. Use one process per DB.
-- Width is the embedding grid's Y dimension, not a property of the head.
.bail on
CREATE TEMP TABLE dispatch AS
SELECT k.dispatch_id AS id,k.name,k.grid_y AS rows,k.duration AS ns,
       c.value * 0.001024 AS fetch_mb
FROM kernels k JOIN fetch_db.counters_collection c
  ON c.dispatch_id=k.dispatch_id AND c.kernel_name=k.name
 AND c.grid_size_x=k.grid_x AND c.grid_size_y=k.grid_y AND c.grid_size_z=k.grid_z
WHERE c.counter_name='FETCH_SIZE';
CREATE UNIQUE INDEX dispatch_key ON dispatch(id);
CREATE TEMP TABLE wide_check(ok INTEGER NOT NULL CHECK(ok=1));
INSERT INTO wide_check SELECT count(*)>0 AND count(*)=(SELECT count(*) FROM kernels)
  AND count(*)=(SELECT count(*) FROM fetch_db.counters_collection WHERE counter_name='FETCH_SIZE')
  AND count(fetch_mb)=count(*) FROM dispatch;

-- Restrict the window calculation to boundaries. The next boundary
-- after a wide target embedding must be its own full Q6_K head.
CREATE TEMP TABLE passes AS
WITH edges AS (
  SELECT id, rows, instr(name,'embed_init_kernel<true>')>0 AS embedding,
         instr(name,'qwen4_q6k_wmma_kernel')>0 AS wide_head
  FROM dispatch WHERE instr(name,'embed_init_kernel<true>')
    OR instr(name,'qwen4_q6k_wmma_kernel') OR instr(name,'qwen4_q6k_gemv_kernel')
), spans AS (
  SELECT *,lead(id) OVER (ORDER BY id) AS last,
         lead(wide_head) OVER (ORDER BY id) AS ends_at_head FROM edges
)
SELECT id AS first,last,rows AS width,ends_at_head FROM spans
WHERE embedding AND rows IN (8,12,16);
INSERT INTO wide_check SELECT count(*)>0 AND count(*)=sum(coalesce(ends_at_head,0))
  AND count(*)=(SELECT count(*) FROM dispatch WHERE instr(name,'qwen4_q6k_wmma_kernel'))
  FROM passes;

CREATE TEMP TABLE wide AS
SELECT p.width,p.first,d.*,
  CASE WHEN instr(name,'moe_gu_') THEN 'gate/up'
       WHEN instr(name,'stream_down') OR instr(name,'grouped_projection') THEN 'down'
       WHEN instr(name,'wmma_dense_eight') OR instr(name,'wmma_wide_kernel') THEN 'wide WMMA'
       WHEN instr(name,'qwen4_q6k_wmma_kernel') THEN 'head'
       WHEN instr(name,'gdn_recur') THEN 'recurrence'
       ELSE 'remaining' END AS family
FROM passes p JOIN dispatch d ON d.id BETWEEN p.first AND p.last;
INSERT INTO wide_check SELECT count(*)=0 FROM (
  SELECT first FROM wide GROUP BY first
  HAVING sum(family='gate/up')<>40 OR sum(family='down')<>40 OR sum(family='head')<>1
);

-- Sum device durations per target pass. Excludes draft, acceptance and
-- rollback. Fetch uses raw counter MB, without a streaming correction.
WITH per_pass AS (
  SELECT width,first,sum(ns) AS total,
         sum(ns) FILTER(WHERE family='gate/up') AS gu,
         sum(ns) FILTER(WHERE family='down') AS down,
         sum(ns) FILTER(WHERE family='wide WMMA') AS dense,
         sum(ns) FILTER(WHERE family='recurrence') AS gdn,
         sum(ns) FILTER(WHERE family='head') AS head,
         sum(fetch_mb) FILTER(WHERE family IN ('gate/up','down')) AS routed_mb
  FROM wide GROUP BY width,first
)
SELECT width,count(*) AS passes,round(avg(total)/1e6,3) AS target_ms,
       round(avg(gu)/1e6,3) AS gu_ms,round(avg(down)/1e6,3) AS down_ms,
       round(avg(dense)/1e6,3) AS dense_ms,round(avg(gdn)/1e6,3) AS gdn_ms,
       round(avg(head)/1e6,3) AS head_ms,round(avg(routed_mb),1) AS routed_fetch_mb
FROM per_pass GROUP BY width;
