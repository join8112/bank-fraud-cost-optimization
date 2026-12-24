-- =============================================================================
-- 03_rule_engine.sql
-- features  ->  rule_hits, rule_performance
--
-- Layer 1 of the defence: a handful of transparent rules a fraud-ops team can
-- explain to a customer and an auditor. They only use request-time fields.
-- BLOCK rules stop the transaction outright; REVIEW rules send it to an analyst.
-- Rule thresholds were set by reading the TRAIN period only; their precision is
-- reported per split so the test-period numbers are honest.
-- =============================================================================

CREATE OR REPLACE TABLE rule_hits AS
WITH flags AS (
    SELECT
        f.tx_id,
        s.split,
        f.is_fraud,
        f.amount,
        i.incident_id,
        -- R1: the whole balance goes by TRANSFER to an account that received
        --     nothing in the last 7 days (account takeover -> fresh mule)
        CASE WHEN f.tx_type = 'TRANSFER' AND f.drains_full_balance = 1
                  AND f.is_new_payee = 1 THEN 1 ELSE 0 END                    AS r1_drain_to_new_payee,
        -- R2: a CASH_OUT that empties the account and matches the amount of a
        --     TRANSFER made in this or the previous hour (transfer -> cash-out chain)
        CASE WHEN f.tx_type = 'CASH_OUT' AND f.drains_full_balance = 1
                  AND f.n_same_amount_transfer_prev_1h > 0 THEN 1 ELSE 0 END  AS r2_matched_cashout,
        -- R3: a large TRANSFER between midnight and 6 am
        CASE WHEN f.tx_type = 'TRANSFER' AND f.is_night = 1
                  AND f.amount >= 1000000 THEN 1 ELSE 0 END                   AS r3_large_night_transfer,
        -- R4: the whole balance leaves by any channel (weaker signal)
        CASE WHEN f.drains_full_balance = 1 THEN 1 ELSE 0 END                 AS r4_drains_balance
    FROM features f
    JOIN split_by_step s USING (step)
    LEFT JOIN fraud_incidents i USING (tx_id)
)
SELECT
    *,
    CASE
        WHEN r1_drain_to_new_payee = 1 OR r2_matched_cashout = 1 THEN 'BLOCK'
        WHEN r3_large_night_transfer = 1 OR r4_drains_balance = 1 THEN 'REVIEW'
        ELSE 'NONE'
    END AS rule_action
FROM flags;

-- precision / recall of every rule and of the combined action, per split.
-- recall counts fraud transactions; incident_recall and amount_recall count each
-- takeover once (hit on either leg = money stopped), so they match the cost model.
CREATE OR REPLACE TABLE rule_performance AS
WITH long AS (
    SELECT split, is_fraud, amount, incident_id, 'R1 drain to new payee' AS rule_name, r1_drain_to_new_payee AS hit FROM rule_hits
    UNION ALL
    SELECT split, is_fraud, amount, incident_id, 'R2 matched cash-out',      r2_matched_cashout      FROM rule_hits
    UNION ALL
    SELECT split, is_fraud, amount, incident_id, 'R3 large night transfer',  r3_large_night_transfer FROM rule_hits
    UNION ALL
    SELECT split, is_fraud, amount, incident_id, 'R4 drains balance',        r4_drains_balance       FROM rule_hits
    UNION ALL
    SELECT split, is_fraud, amount, incident_id, 'Action = BLOCK',           CASE WHEN rule_action = 'BLOCK' THEN 1 ELSE 0 END FROM rule_hits
    UNION ALL
    SELECT split, is_fraud, amount, incident_id, 'Action = BLOCK or REVIEW', CASE WHEN rule_action <> 'NONE' THEN 1 ELSE 0 END FROM rule_hits
),
by_transaction AS (
    SELECT split, rule_name, SUM(hit) AS n_hits, SUM(hit * is_fraud) AS n_fraud_hit, SUM(is_fraud) AS n_fraud
    FROM long
    GROUP BY split, rule_name
),
incident AS (
    SELECT split, rule_name, incident_id, MAX(hit) AS hit, MAX(amount) AS amount
    FROM long
    WHERE is_fraud = 1
    GROUP BY split, rule_name, incident_id
),
by_incident AS (
    SELECT split, rule_name, SUM(hit) * 1.0 / COUNT(*) AS incident_recall, SUM(hit * amount) / SUM(amount) AS amount_recall
    FROM incident
    GROUP BY split, rule_name
)
SELECT
    t.split,
    t.rule_name,
    t.n_hits,
    t.n_fraud_hit,
    ROUND(t.n_fraud_hit * 1.0 / NULLIF(t.n_hits, 0), 4)   AS precision,
    ROUND(t.n_fraud_hit * 1.0 / NULLIF(t.n_fraud, 0), 4)  AS recall,
    ROUND(i.incident_recall, 4)                           AS incident_recall,
    ROUND(i.amount_recall, 4)                             AS amount_recall,
    RANK() OVER (PARTITION BY t.split ORDER BY t.n_fraud_hit * 1.0 / NULLIF(t.n_hits, 0) DESC NULLS LAST)
                                                          AS precision_rank
FROM by_transaction t
LEFT JOIN by_incident i USING (split, rule_name)
ORDER BY t.split, t.rule_name;
