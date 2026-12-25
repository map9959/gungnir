-- SQLite, rocprofv3 kernel trace, one M4 essay, no warmup, dense Q6_K
-- or three-bit filter with exact Q6_K anchors and survivor reduction.
-- Run before optional counter joins. Dispatch IDs are local to one process.
.bail on
CREATE TEMP TABLE raw AS
SELECT dispatch_id AS id, name, grid_x, duration AS ns,
       CASE WHEN instr(name,'qwen4_q6k_gemv_kernel<') THEN
         CAST(substr(name,instr(name,'gemv_kernel<')+12,1) AS INTEGER) END AS head
FROM kernels;
CREATE UNIQUE INDEX raw_id ON raw(id);
CREATE TEMP TABLE solo AS
WITH marks AS (
  SELECT *, lag(name) OVER (ORDER BY id) AS previous,
          lag(name,2) OVER (ORDER BY id) AS previous_two,
         max(CASE WHEN instr(name,'ple_cache_plan_kernel') THEN id END)
              OVER (ORDER BY id) AS target,
         max(CASE WHEN instr(name,'embed_init_kernel<false>') THEN id END)
              OVER (ORDER BY id) AS draft,
          min(CASE WHEN head IS NOT NULL THEN id END)
               OVER (ORDER BY id ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING) AS next_head,
          max(CASE WHEN head IS NOT NULL THEN id END)
               OVER (ORDER BY id ROWS BETWEEN 4 PRECEDING AND CURRENT ROW) AS last_head
  FROM raw
), phases AS (
  -- The gathered Q6_K anchor marks a screened cycle. The first argmax
  -- precedes that marker; the norm, list, gather and final argmax follow.
  SELECT m.*, h.head AS width FROM marks m LEFT JOIN raw h
    ON h.id=CASE WHEN instr(m.name,'screen_q8_norm') OR instr(m.name,'screen_candidates')
                   OR instr(m.name,'q6k_greedy_parts')
                   OR (instr(m.name,'argmax_stage') AND NOT instr(m.previous,'filter_scores')
                       AND NOT instr(m.previous_two,'filter_scores'))
                 THEN m.last_head ELSE m.next_head END
  WHERE m.id > (SELECT min(id)+2 FROM raw WHERE head IS NOT NULL)
)
SELECT id,name,ns,width,
  CASE
    WHEN instr(name,'__amd_rocclr') THEN 'copy/fill'
    WHEN instr(name,'gdn_commit') THEN 'commit'
    WHEN coalesce(draft,0)>coalesce(target,0) THEN 'draft/catch-up'
    WHEN head IS NOT NULL OR instr(name,'argmax_stage') OR instr(name,'filter_scores')
      OR instr(name,'screen_q8_norm') OR instr(name,'screen_candidates')
      OR instr(name,'q6k_greedy_parts') THEN 'target head'
    WHEN instr(name,'moe_gu_') THEN 'routed gate/up'
    WHEN instr(name,'stream_down') OR instr(name,'moe_down') OR instr(name,'grouped_projection') THEN 'routed down'
    WHEN instr(name,'hc_') THEN 'HC'
    WHEN instr(name,'qwen4_router_shared_q8_kernel') THEN 'router + shared gate/up'
    WHEN instr(name,'shared_') OR (instr(name,'q8_gemv') AND
         (instr(name,'false, true>') OR instr(previous,'shared_gu_')
          OR instr(previous,'qwen4_router_shared_q8_kernel')))
         OR instr(name,'combine_expert') THEN 'shared + combine'
    WHEN instr(name,'router_') THEN 'router'
    -- Charge the entire fused input projection to dense, including convolution.
    WHEN instr(name,'qwen4_gdn_verify_q8_kernel') THEN 'dense'
    WHEN instr(name,'gdn_') THEN 'GDN'
    WHEN instr(name,'ple_') OR (instr(name,'bf16_lds_exact') AND grid_x>4096) THEN 'PLE'
    WHEN instr(name,'q8_gemv') OR instr(name,'qkv_gemv') OR instr(name,'project_kernel')
         OR instr(name,'qwen4_output_q8_kernel') THEN 'dense'
    WHEN instr(name,'qsa_') OR instr(name,'bf16_lds_exact') OR instr(name,'_kv_') OR instr(name,'rope_') THEN 'attention'
    WHEN instr(name,'embed_init_kernel<true>') THEN 'embedding'
    ELSE 'other'
  END AS family
FROM phases;
CREATE TEMP TABLE totals AS
SELECT count(*) AS cycles FROM solo WHERE instr(name,'qwen4_q6k_gemv_kernel<');
CREATE TEMP TABLE sanity (
  n INTEGER NOT NULL CHECK(n > 0), plans INTEGER CHECK(plans=n),
  heads INTEGER CHECK(heads=3*n), gates INTEGER CHECK(gates=40*n),
  downs INTEGER CHECK(downs=40*n), unknowns INTEGER CHECK(unknowns=0)
);
INSERT INTO sanity SELECT cycles, sum(instr(name,'ple_cache_plan_kernel')>0),
  sum(family='target head')-5*sum(instr(name,'filter_scores')>0),sum(family='routed gate/up'),sum(family='routed down'),
  sum(family='other') FROM solo,totals;
SELECT cycles, count(*) AS dispatches, round(sum(ns)/1e6/cycles,3) AS ms_per_cycle FROM solo,totals;
SELECT family,round(count(*)*1.0/cycles,2) AS calls_per_cycle,round(sum(ns)/1e6/cycles,3) AS ms_per_cycle
FROM solo,totals GROUP BY family ORDER BY sum(ns) DESC;
-- Use all cycles for the request-level comparison. These groups exhaust
-- the trace, including post-head work that has no following target width.
SELECT CASE WHEN family IN ('copy/fill','commit') THEN 'commit and copies'
            WHEN family IN ('target head','draft/catch-up') THEN family
            ELSE 'target body' END AS phase,
       count(*) AS dispatches,round(sum(ns)/1e6/cycles,5) AS ms_per_cycle
FROM solo,totals GROUP BY phase;
SELECT width, count(*)/40 AS cycles, round(sum(ns)/1e6*40/count(*),3) AS routed_gate_ms
FROM solo WHERE family='routed gate/up' GROUP BY width;

-- Standardize the full essay to the recorded forced-MTP histogram.
-- Width one has zero weight. Commit/copy work after reduction can
-- belong to the previous cycle, so only include target body families.
WITH weights(width,n) AS (VALUES(2,54),(3,43),(4,49)),
observed AS (
  SELECT width,count(*) AS samples FROM solo WHERE instr(name,'qwen4_q6k_gemv_kernel<') GROUP BY width
)
SELECT family,round(sum(ns*1.0*n/samples)/146e6,3) AS standardized_ms
FROM solo JOIN observed USING(width) JOIN weights USING(width)
WHERE (SELECT cycles FROM totals)=149 AND family NOT IN ('commit','copy/fill','draft/catch-up')
GROUP BY family HAVING count(DISTINCT width)=3 ORDER BY sum(ns) DESC;
