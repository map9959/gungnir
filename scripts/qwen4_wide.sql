-- SQLite on a rocprofv3 gungnir-verify-width trace. Attach a separate
-- FETCH_SIZE pass of the same replay as fetch_db. Use one process per DB.
-- Width is the embedding grid's Y dimension, not a property of the head.
.bail on
CREATE TEMP TABLE dispatch AS
SELECT row_number() OVER (ORDER BY k.dispatch_id) AS id,k.name,k.grid_y AS rows,k.duration AS ns,
       k.dispatch_id,
       c.value * 0.001024 AS fetch_mb
FROM kernels k JOIN fetch_db.counters_collection c
  ON c.dispatch_id=k.dispatch_id AND c.kernel_name=k.name
 AND c.grid_size_x=k.grid_x AND c.grid_size_y=k.grid_y AND c.grid_size_z=k.grid_z
WHERE c.counter_name='FETCH_SIZE';
CREATE UNIQUE INDEX dispatch_key ON dispatch(dispatch_id);
CREATE UNIQUE INDEX dispatch_order ON dispatch(id);
CREATE TEMP TABLE wide_check(ok INTEGER NOT NULL CHECK(ok=1));
INSERT INTO wide_check SELECT count(*)>0 AND count(*)=(SELECT count(*) FROM kernels)
  AND count(*)=(SELECT count(*) FROM fetch_db.counters_collection WHERE counter_name='FETCH_SIZE')
  AND count(fetch_mb)=count(*) FROM dispatch;

-- Include final argmax in both paths. Validate the full sequence so the
-- anchor and gather are never counted as separate verification passes.
CREATE TEMP TABLE heads AS
WITH stages AS (
  SELECT id,CASE WHEN instr(name,'wide_filter_scores') THEN 'F'
                 WHEN instr(name,'qwen4_q6k_wmma_kernel') THEN 'Q'
                 WHEN instr(name,'argmax_stage1') THEN '1'
                 WHEN instr(name,'argmax_stage2') THEN '2'
                 WHEN instr(name,'screen_q8_norm') THEN 'N'
                 WHEN instr(name,'screen_candidates') THEN 'C'
                 ELSE '.' END AS op FROM dispatch
), sequences AS (
  SELECT id,op,group_concat(op,'') OVER (ORDER BY id ROWS BETWEEN CURRENT ROW AND 8 FOLLOWING) AS seq,
         lag(op) OVER (ORDER BY id) AS prev FROM stages
)
SELECT id,CASE WHEN op='F' THEN 9 ELSE 3 END AS n,
       CASE WHEN op='F' THEN seq='F12QNCQ12' ELSE substr(seq,1,3)='Q12' END AS valid
FROM sequences WHERE op='F' OR (op='Q' AND coalesce(prev,'.') NOT IN ('2','C'));
INSERT INTO wide_check SELECT min(valid)=1 AND
  sum(1+(n=9))=(SELECT count(*) FROM dispatch WHERE instr(name,'qwen4_q6k_wmma_kernel')) FROM heads;

CREATE TEMP TABLE passes AS
WITH edges AS (
  SELECT id, rows, instr(name,'embed_init_kernel<true>')>0 AS embedding,0 AS n
  FROM dispatch WHERE instr(name,'embed_init_kernel<true>')
    OR instr(name,'qwen4_q6k_gemv_kernel')
  UNION ALL SELECT id,0,0,n FROM heads
), spans AS (
  SELECT *,lead(id) OVER (ORDER BY id) AS head_start,
         lead(n) OVER (ORDER BY id) AS head_calls FROM edges
)
SELECT id AS first,head_start,head_calls,head_start+head_calls-1 AS last,rows AS width FROM spans
WHERE embedding AND rows IN (8,12,16);
INSERT INTO wide_check SELECT count(*)>0 AND count(*)=sum(coalesce(head_calls>0,0))
  AND count(*)=(SELECT count(*) FROM heads) AND sum(head_calls=9 AND width<>8)=0
  FROM passes;

CREATE TEMP TABLE wide AS
SELECT p.width,p.first,p.head_calls,d.*,
  CASE WHEN instr(name,'moe_gu_') THEN 'gate/up'
       WHEN instr(name,'stream_down') OR instr(name,'grouped_projection') THEN 'down'
       WHEN instr(name,'wmma_dense_eight') OR instr(name,'wmma_wide_kernel') THEN 'wide WMMA'
       WHEN d.id>=p.head_start THEN 'head'
       WHEN instr(name,'gdn_recur') THEN 'recurrence'
       ELSE 'remaining' END AS family
FROM passes p JOIN dispatch d ON d.id BETWEEN p.first AND p.last;
INSERT INTO wide_check SELECT count(*)=0 FROM (
  SELECT first FROM wide GROUP BY first
  HAVING sum(family='gate/up')<>40 OR sum(family='down')<>40 OR sum(family='head')<>head_calls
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
