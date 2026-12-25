-- Run after qwen4_solo.sql on a dense-head M4 kernel trace. Use device
-- timestamps: adding concurrent router and shared launches overcounts time.
.bail on
CREATE TEMP TABLE projection_pairs AS
WITH branches AS (
  SELECT s.id, s.width, s.family='router' AS router, k.start AS a, k.end AS b,
         row_number() OVER (ORDER BY s.id) AS seq
  FROM solo s JOIN kernels k ON s.id=k.dispatch_id
  WHERE s.family='router' OR
        (s.family='shared + combine' AND instr(s.name,'shared_gu_silu_'))
), pairs AS (
  SELECT (seq-1)/2 AS pair, min(width) AS width, max(width) AS last_width,
         count(*) AS n, sum(router) AS routers, max(b)-min(a) AS span,
         max(0,min(b)-max(a)) AS overlap, sum(b-a) AS work
  FROM branches GROUP BY (seq-1)/2
)
SELECT * FROM pairs
UNION ALL
SELECT NULL,width,width,2,1,ns,0,ns FROM solo WHERE family='router + shared gate/up';
CREATE TEMP TABLE projection_check(ok INTEGER NOT NULL CHECK(ok=1));
INSERT INTO projection_check SELECT
  (SELECT count(*) FROM projection_pairs)=40*cycles AND NOT EXISTS (
    SELECT 1 FROM projection_pairs
    WHERE n<>2 OR routers<>1 OR width IS NULL OR width<>last_width
       OR span<=0 OR overlap<0 OR work<overlap
  ) FROM totals;
SELECT width,count(*) AS pairs,round(avg(span)/1e3,3) AS span_us,
       round(avg(overlap)/1e3,3) AS overlap_us,
       round(avg(work-overlap)/1e3,3) AS busy_us
FROM projection_pairs GROUP BY width;

-- Native Q8 narrow verification: classify by operation, not grid size.
WITH ops AS (
  SELECT width,ns,
         CASE WHEN family<>'dense' THEN family
              WHEN instr(name,'qkv_gemv_kernel') THEN 'attention QKV'
              WHEN instr(name,'qwen4_gdn_verify_q8_kernel') THEN 'GDN input + controls + convolution'
              WHEN instr(name,', true, false>') THEN 'GDN input + controls'
              WHEN instr(name,', false, false>') OR instr(name,'qwen4_output_q8_kernel') THEN 'output'
              ELSE 'other dense' END AS op
  FROM solo WHERE family IN ('dense','routed gate/up','routed down')
)
SELECT op,count(*) AS calls,round(sum(ns)/1e6/cycles,4) AS ms_per_cycle,
       round(avg(ns) FILTER(WHERE width=3)/1e3,3) AS width3_us
FROM ops,totals GROUP BY op ORDER BY sum(ns) DESC;
