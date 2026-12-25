-- Open data/cases.sqlite3 with SQLite after scoring transactions.
-- 1. Daily case volume and risk distribution
SELECT date(created_at) AS day, band, COUNT(*) AS cases,
       ROUND(AVG(probability)*100,2) AS mean_probability_pct
FROM cases GROUP BY day,band ORDER BY day DESC,band;
-- 2. Review queue and analyst dispositions
SELECT band,status,COUNT(*) AS cases
FROM cases GROUP BY band,status ORDER BY band,status;
-- 3. Confirmed fraud share among definitive analyst decisions, not all flagged cases
SELECT band,
       COUNT(*) AS definitive_cases,
       ROUND(100.0*SUM(status='CONFIRMED_FRAUD')/COUNT(*),2) AS confirmed_share_pct
FROM cases
WHERE status IN ('CONFIRMED_FRAUD','FALSE_POSITIVE')
GROUP BY band;
-- 4. Features for case exploration (SQLite JSON support)
SELECT id, probability, json_extract(features,'$.amount') AS amount,
       json_extract(features,'$.merchant_risk_score') AS merchant_risk_score,
       status,model_version
FROM cases ORDER BY probability DESC;
-- 5. Audit trail
SELECT case_id,created_at,old_status,new_status FROM case_events ORDER BY created_at DESC;
