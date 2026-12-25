-- After qwen4_solo.sql on a native Q8 trunk with a Q5_K draft layer.
-- Match the generic draft projection by its immediate HC post consumer.
-- These are device duration sums; overlapping kernels may double-count time.
.bail on
CREATE TEMP TABLE hc AS
WITH ordered AS (
  SELECT *, lead(name) OVER (ORDER BY id) AS next_name FROM solo
)
SELECT id, ns, CASE WHEN family='HC' THEN 'target' ELSE 'draft' END AS phase,
       CASE WHEN family='HC' THEN width END AS rows,
       CASE WHEN instr(name,'hc_down_post_kernel') THEN 'post'
            WHEN instr(name,'hc_post_up_') THEN 'post + up'
            WHEN instr(name,'hc_up_collapse') THEN 'up'
            WHEN instr(name,'hc_down_splitk') OR instr(name,'hc_draft_down_q5')
              OR instr(name,'project_kernel') THEN 'down'
            WHEN instr(name,'hc_combine_norm') OR instr(name,'hc_decode_norm_kernel<true') THEN 'combine + norm'
            WHEN instr(name,'hc_grouped_norm') OR instr(name,'hc_decode_norm_kernel<false') THEN 'norm'
            ELSE 'unknown' END AS stage
FROM ordered
WHERE family='HC' OR (family='draft/catch-up' AND
   (instr(name,'hc_') OR (instr(name,'project_kernel') AND
     (instr(next_name,'hc_down_post_kernel') OR instr(next_name,'hc_post_up_')))));

CREATE TEMP TABLE hc_check (
  unknowns INTEGER NOT NULL CHECK(unknowns=0),
  target_down INTEGER NOT NULL CHECK(target_down=81*n),
  target_up INTEGER NOT NULL CHECK(target_up=81*n),
  draft_down INTEGER NOT NULL CHECK(draft_down>0 AND draft_down=draft_post+fused AND draft_post=draft_up),
  draft_post INTEGER, draft_up INTEGER, fused INTEGER, n INTEGER NOT NULL CHECK(n>0)
);
INSERT INTO hc_check
SELECT sum(stage='unknown'), sum(phase='target' AND stage='down'),
       sum(phase='target' AND stage='post + up'), sum(phase='draft' AND stage='down'),
       sum(phase='draft' AND stage='post'), sum(phase='draft' AND stage='up'),
       sum(phase='draft' AND stage='post + up'), cycles
FROM hc, totals;
SELECT phase, stage, count(*) AS calls, round(avg(ns)/1e3,3) AS mean_us,
       round(sum(ns)/1e6/cycles,4) AS ms_per_cycle
FROM hc, totals GROUP BY phase, stage ORDER BY phase, sum(ns) DESC;
SELECT rows, sum(stage='down')/81 AS cycles, round(sum(ns)/1e6*81/sum(stage='down'),4) AS target_hc_ms
FROM hc WHERE phase='target'
GROUP BY rows;
