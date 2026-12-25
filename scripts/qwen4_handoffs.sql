-- Run on a single-process rocprofv3 kernel trace with a separate
-- FETCH_SIZE replay attached as fetch_db. Use a single-output prefill.
-- Adjacency is dispatch order; confirm data dependencies in the engine.
.bail on
CREATE TEMP TABLE timed AS
SELECT k.dispatch_id AS id,k.name,k.duration AS ns,c.value*0.001024 AS fetch_mb
FROM kernels k JOIN fetch_db.counters_collection c
  ON k.dispatch_id=c.dispatch_id AND k.name=c.kernel_name
 AND k.grid_x=c.grid_size_x AND k.grid_y=c.grid_size_y AND k.grid_z=c.grid_size_z
WHERE c.counter_name='FETCH_SIZE';
CREATE UNIQUE INDEX timed_id ON timed(id);
CREATE TEMP TABLE coverage(ok INTEGER NOT NULL CHECK(ok=1));
INSERT INTO coverage SELECT count(*)>0 AND count(*)=(SELECT count(*) FROM kernels)
  AND count(*)=(SELECT count(*) FROM fetch_db.counters_collection WHERE counter_name='FETCH_SIZE')
  AND count(fetch_mb)=count(*) FROM timed;

WITH adjacent AS (
  SELECT *,lead(name) OVER w AS consumer,lead(ns) OVER w AS next_ns,
         lead(fetch_mb) OVER w AS next_mb
  FROM timed WINDOW w AS (ORDER BY id)
), boundaries(producer,reader) AS (
  VALUES ('combine_bf16_vec_kernel','hc_combine_norm_quant_kernel'),
         ('qsa_score_blocks_kernel','qsa_select_topk_kernel'),
         ('qsa_score_select_kernel','qsa_group_union_kernel'),
         ('qsa_select_topk_kernel','qsa_group_union_kernel'),
         ('qsa_shared_kv_prefill','pack_activation_tiles'),
         ('hc_down_post_kernel','gated_prefill'),
         ('conv_norm_parallel','conv_update_history'),
         -- The fused V scan consumes history before the update. The
         -- two pairs overlap; do not sum their scan times or fetches.
         ('conv_norm_parallel','scan_and_gate_v128_c16'),
         ('scan_and_gate_v128_c16','conv_update_history')
)
SELECT producer,reader,count(*) AS pairs,round(sum(ns)/1e6,3) AS producer_ms,
       round(sum(next_ns)/1e6,3) AS consumer_ms,
       round(sum(fetch_mb+next_mb)/1000,3) AS raw_fetch_gb
FROM adjacent JOIN boundaries ON instr(name,producer) AND instr(consumer,reader)
GROUP BY producer,reader ORDER BY sum(ns+next_ns) DESC;

-- Weight expansion intervenes before the next projection reads packed X.
SELECT 'routed_hc_prefill' AS fused,count(*) AS calls,
       round(sum(ns)/1e6,3) AS fused_ms,round(sum(fetch_mb)/1000,3) AS raw_fetch_gb
FROM timed WHERE instr(name,'routed_hc_prefill') HAVING count(*)>0;
