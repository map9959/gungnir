-- SQLite on a single-process rocprofv3 kernel trace of adaptive DFlash2
-- option 2. Isolate dense-attention assisted proposals, excluding ring
-- fill, target verification and any later sequential MTP fallback.
.bail on
CREATE TEMP TABLE events AS
SELECT dispatch_id AS id, name, duration AS ns,
       lead(name) OVER (ORDER BY dispatch_id) AS following
FROM kernels;
CREATE UNIQUE INDEX event_id ON events(id);

CREATE TEMP TABLE proposal AS
WITH markers AS (
  SELECT *,
    max(id) FILTER (WHERE instr(name,'embed_init_kernel<false>')
                        AND instr(following,'df2::norm')) OVER w AS first,
    max(id) FILTER (WHERE (instr(name,'qwen4_q6k_wmma_kernel') OR instr(name,'filter_scores<7>'))
                        AND instr(following,'df2::top16<false>')) OVER w AS head,
    max(id) FILTER (WHERE instr(name,'df2::top16<true>')) OVER w AS shortlist,
    max(id) FILTER (WHERE instr(name,'embed_init_kernel<false>')
                        AND instr(following,'qwen4_mtp_eh_prep_kernel')) OVER w AS assist
  FROM events WINDOW w AS (ORDER BY id)
)
SELECT first, head, shortlist, assist, id AS last FROM markers
WHERE instr(name,'df2::select') AND assist > shortlist;

CREATE TEMP TABLE checked(ok INTEGER NOT NULL CHECK(ok=1));
INSERT INTO checked SELECT count(*)>0 AND count(DISTINCT first)=count(*)
  AND min(first<head AND head<shortlist AND shortlist<assist AND assist<last)=1
FROM proposal;

WITH stages AS (
  SELECT first, ns, CASE
    WHEN id<head THEN 'mask network'
    WHEN id=head AND instr(name,'filter_scores<7>') THEN 'draft three-bit head'
    WHEN id=head THEN 'draft Q6_K head'
    WHEN id<shortlist AND NOT instr(name,'df2::top16<false>') THEN 'Q6_K rescore and indexing'
    WHEN id<=shortlist THEN 'top 16'
    WHEN id<assist THEN 'position copy'
    WHEN id<last THEN 'MTP assist'
    ELSE 'selector' END AS stage
  FROM proposal JOIN events ON id BETWEEN first AND last
)
SELECT stage,count(DISTINCT first) AS blocks,round(sum(ns)/1e6/count(DISTINCT first),4) AS ms_per_block
FROM stages GROUP BY stage ORDER BY sum(ns) DESC;
