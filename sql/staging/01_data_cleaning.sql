-- =============================================================================
-- 01_data_cleaning.sql
-- raw_transactions  ->  stg_transactions, dq_summary
--
-- raw_transactions is the PaySim log loaded as-is, plus tx_id = position in
-- the file. PaySim's step is one hour; rows inside the same hour are in event
-- order in the file, so (step, tx_id) is our event clock.
-- =============================================================================

-- ---- 1. data-quality summary on the raw file (conditional aggregation) --------
CREATE OR REPLACE TABLE dq_summary AS
SELECT
    COUNT(*)                                                        AS n_rows,
    COUNT(DISTINCT nameOrig)                                        AS n_orig_accounts,
    COUNT(DISTINCT nameDest)                                        AS n_dest_accounts,
    MIN(step)                                                       AS min_step,
    MAX(step)                                                       AS max_step,
    SUM(CASE WHEN amount IS NULL OR amount <= 0 THEN 1 ELSE 0 END)  AS n_nonpositive_amount,
    SUM(CASE WHEN nameOrig IS NULL OR nameDest IS NULL THEN 1 ELSE 0 END) AS n_missing_account,
    SUM(CASE WHEN oldbalanceOrg < 0 OR oldbalanceDest < 0 THEN 1 ELSE 0 END) AS n_negative_balance,
    SUM(isFraud)                                                    AS n_fraud,
    SUM(isFlaggedFraud)                                             AS n_legacy_flagged,
    COUNT(*) - (SELECT COUNT(*) FROM (SELECT DISTINCT step, type, amount, nameOrig, nameDest,
                                             oldbalanceOrg, oldbalanceDest FROM raw_transactions))
                                                                    AS n_exact_duplicates,
    SUM(CASE WHEN isFlaggedFraud = 1 AND isFraud = 1 THEN 1 ELSE 0 END) AS n_legacy_flagged_fraud,
    -- recorded balances that do not add up (a PaySim artefact, see report 01)
    SUM(CASE WHEN nameDest NOT LIKE 'M%'
              AND ABS(oldbalanceDest + amount - newbalanceDest) > 1 THEN 1 ELSE 0 END) AS n_dest_balance_mismatch
FROM raw_transactions;

-- ---- 2. cleaned staging table -------------------------------------------------
CREATE OR REPLACE TABLE stg_transactions AS
WITH dedup AS (
    -- exact duplicate records (same everything but the file position) are
    -- logged twice by an upstream system; keep the first copy
    SELECT *
    FROM raw_transactions
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY step, type, amount, nameOrig, nameDest, oldbalanceOrg, oldbalanceDest
        ORDER BY tx_id) = 1
),
typed AS (
    SELECT
        tx_id,
        CAST(step AS INTEGER)                               AS step,
        -- some PaySim copies spell the type CASH-OUT; normalise to CASH_OUT
        REPLACE(UPPER(TRIM(type)), '-', '_')                AS tx_type,
        CAST(amount AS DOUBLE)                              AS amount,
        nameOrig                                            AS orig_account,
        nameDest                                            AS dest_account,
        COALESCE(oldbalanceOrg, 0)                          AS orig_balance_before,
        COALESCE(newbalanceOrig, 0)                         AS orig_balance_after,
        COALESCE(oldbalanceDest, 0)                         AS dest_balance_before,
        COALESCE(newbalanceDest, 0)                         AS dest_balance_after,
        CAST(isFraud AS INTEGER)                            AS is_fraud,
        CAST(isFlaggedFraud AS INTEGER)                     AS is_legacy_flagged
    FROM dedup
    WHERE amount > 0
      AND nameOrig IS NOT NULL
      AND nameDest IS NOT NULL
)
SELECT
    *,
    (step - 1) // 24 + 1                                    AS day,
    (step - 1) % 24                                         AS hour_of_day,
    dest_account LIKE 'M%'                                  AS dest_is_merchant,
    -- event clock: hour first, file order inside the hour (tx_id < 10 million)
    CAST(step AS BIGINT) * 10000000 + tx_id                 AS event_t
FROM typed;
