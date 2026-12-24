-- =============================================================================
-- 02_feature_eng.sql
-- stg_transactions  ->  features (one row per scored transaction), split_summary
--
-- Rule for every feature: it may only use what the bank knows at the moment
-- the transaction is authorised, i.e. this row's own request fields and rows
-- that happened strictly earlier on the event clock (event_t). Window frames
-- therefore always end at "1 PRECEDING".
--
-- event_t = step * 10,000,000 + tx_id. The log only has whole hours, so "the
-- previous N hours" means: earlier rows of this clock hour plus the N clock
-- hours before it. That is a RANGE of N * 10,000,000 + 9,999,999. (N * 10,000,000
-- alone would never reach the Nth hour back, because its rows have smaller tx_ids:
-- a cash-out at 14:00 would not see a transfer made at 13:59.)
--
-- History features use bounded look-backs (1h / 24h / 7d), never "all history
-- so far": in a 31-day extract an all-history count keeps growing with the
-- calendar, so the model would learn the date rather than the behaviour and
-- the inputs would drift (PSI > 1) by construction. The first 7 days are a
-- warm-up period that only feeds history and is not used to train or test.
--
-- History follows the money. A CASH_IN is a deposit: it raises the balance of
-- nameOrig and lowers that of nameDest (dq_balance_direction). It is therefore
-- left out of both histories: the payer did not spend and the payee did not receive.
--
-- Fields recorded after settlement (orig_balance_after, dest_balance_after)
-- are kept with a post_ prefix for the leakage demonstration only; they are
-- never used by the production models.
-- =============================================================================

CREATE OR REPLACE TABLE features AS
WITH
-- ---- 1. history of the paying (origin) account: money sent ---------------------
orig_hist AS (
    SELECT
        tx_id,
        COUNT(*)    FILTER (tx_type <> 'CASH_IN') OVER w_orig_7d   AS orig_n_prev_7d,
        AVG(amount) FILTER (tx_type <> 'CASH_IN') OVER w_orig_7d   AS orig_avg_amount_prev_7d,
        COUNT(*)    FILTER (tx_type <> 'CASH_IN') OVER w_orig_24h  AS orig_n_prev_24h,
        COALESCE(SUM(amount) FILTER (tx_type <> 'CASH_IN') OVER w_orig_24h, 0) AS orig_amount_prev_24h
    FROM stg_transactions
    WINDOW
        w_orig_7d  AS (PARTITION BY orig_account ORDER BY event_t
                       RANGE BETWEEN 1689999999 PRECEDING AND 1 PRECEDING),
        w_orig_24h AS (PARTITION BY orig_account ORDER BY event_t
                       RANGE BETWEEN 249999999 PRECEDING AND 1 PRECEDING)
),
-- ---- 2. history of the receiving (destination) account: money received ---------
dest_hist AS (
    SELECT
        tx_id,
        COUNT(*) FILTER (tx_type <> 'CASH_IN') OVER w_dest_7d          AS dest_n_in_prev_7d,
        COUNT(*) FILTER (tx_type <> 'CASH_IN') OVER w_dest_1h          AS dest_n_in_prev_1h,
        COUNT(*) FILTER (tx_type <> 'CASH_IN') OVER w_dest_24h         AS dest_n_in_prev_24h,
        COALESCE(SUM(amount) FILTER (tx_type <> 'CASH_IN') OVER w_dest_24h, 0)
                                                                       AS dest_amount_in_prev_24h,
        -- conditional aggregation inside a window: incoming TRANSFERs only
        COALESCE(SUM(CASE WHEN tx_type = 'TRANSFER' THEN 1 ELSE 0 END) OVER w_dest_24h, 0)
                                                                       AS dest_n_transfer_in_prev_24h,
        -- hours since the payee last received money, capped at 7 days
        COALESCE(step - MAX(step) FILTER (tx_type <> 'CASH_IN') OVER w_dest_7d, 168)
                                                                       AS dest_hours_since_last_in
    FROM stg_transactions
    WINDOW
        w_dest_7d  AS (PARTITION BY dest_account ORDER BY event_t
                       RANGE BETWEEN 1689999999 PRECEDING AND 1 PRECEDING),
        w_dest_1h  AS (PARTITION BY dest_account ORDER BY event_t
                       RANGE BETWEEN 19999999 PRECEDING AND 1 PRECEDING),
        w_dest_24h AS (PARTITION BY dest_account ORDER BY event_t
                       RANGE BETWEEN 249999999 PRECEDING AND 1 PRECEDING)
),
-- ---- 3. "transfer, then cash out the same amount within the hour" -------------
-- The classic account-takeover pattern: the stolen balance is moved to a mule
-- and cashed out immediately. For each row, count earlier TRANSFERs of the
-- exact same amount in the previous hour (any account).
pair_hist AS (
    SELECT
        tx_id,
        COALESCE(SUM(CASE WHEN tx_type = 'TRANSFER' THEN 1 ELSE 0 END) OVER (
            PARTITION BY amount ORDER BY event_t
            RANGE BETWEEN 19999999 PRECEDING AND 1 PRECEDING), 0)      AS n_same_amount_transfer_prev_1h
    FROM stg_transactions
    WHERE tx_type IN ('TRANSFER', 'CASH_OUT')
),
-- ---- 4. the transactions we score ---------------------------------------------
scored AS (
    SELECT *
    FROM stg_transactions
    WHERE tx_type IN ('TRANSFER', 'CASH_OUT')
)
SELECT
    s.tx_id,
    s.step,
    s.day,
    s.hour_of_day,
    s.tx_type,
    CASE WHEN s.tx_type = 'TRANSFER' THEN 1 ELSE 0 END                 AS is_transfer,
    CASE WHEN s.hour_of_day BETWEEN 0 AND 5 THEN 1 ELSE 0 END          AS is_night,
    s.amount,
    s.orig_balance_before,
    s.dest_balance_before,
    -- request-time balance features
    CASE WHEN s.orig_balance_before = 0 THEN 1 ELSE 0 END              AS orig_balance_zero,
    CASE WHEN s.dest_balance_before = 0 THEN 1 ELSE 0 END              AS dest_balance_zero,
    s.amount / NULLIF(s.orig_balance_before, 0)                        AS amount_to_orig_balance,
    CASE WHEN s.orig_balance_before > 0
          AND ABS(s.amount - s.orig_balance_before) < 1 THEN 1 ELSE 0 END AS drains_full_balance,
    -- origin-account history
    o.orig_n_prev_7d,
    o.orig_n_prev_24h,
    o.orig_amount_prev_24h,
    s.amount / NULLIF(o.orig_avg_amount_prev_7d, 0)                    AS amount_vs_orig_avg,
    -- destination-account history ("new payee" = nothing received in 7 days)
    CASE WHEN d.dest_n_in_prev_7d = 0 THEN 1 ELSE 0 END                AS is_new_payee,
    d.dest_n_in_prev_7d,
    d.dest_n_in_prev_1h,
    d.dest_n_in_prev_24h,
    d.dest_amount_in_prev_24h,
    d.dest_n_transfer_in_prev_24h,
    d.dest_hours_since_last_in,
    -- pattern feature
    p.n_same_amount_transfer_prev_1h,
    -- post-settlement fields: leakage demo only, NOT for the production model
    s.orig_balance_before - s.amount - s.orig_balance_after            AS post_balance_error_orig,
    s.dest_balance_before + s.amount - s.dest_balance_after            AS post_balance_error_dest,
    -- labels and the legacy flag
    s.is_legacy_flagged,
    s.is_fraud
FROM scored s
JOIN orig_hist o USING (tx_id)
JOIN dest_hist d USING (tx_id)
JOIN pair_hist p USING (tx_id);

-- ---- 5. fraud incidents: count stolen money once ---------------------------------
-- One takeover is logged twice: the TRANSFER to the mule and the CASH_OUT of the
-- same amount in the same hour. Both rows are fraud, but it is one loss. Pair the
-- k-th fraud TRANSFER with the k-th fraud CASH_OUT of the same (step, amount);
-- a row without a partner is an incident of its own.
-- This uses the label, so it is for evaluation and costs only, never a feature.
CREATE OR REPLACE TABLE fraud_incidents AS
WITH legs AS (
    SELECT
        tx_id, step, amount,
        ROW_NUMBER() OVER (PARTITION BY step, amount, tx_type ORDER BY tx_id) AS k
    FROM features
    WHERE is_fraud = 1
)
SELECT
    tx_id,
    DENSE_RANK() OVER (ORDER BY step, amount, k)                       AS incident_id
FROM legs;

-- ---- 6. time-based split on the cumulative share of scored transactions --------
-- Days 1-7 (steps 1-168) are warm-up: they only provide 7-day history.
-- The rest is cut at whole hours so no hour is split between two sets.
CREATE OR REPLACE TABLE split_by_step AS
WITH per_step AS (
    SELECT step, COUNT(*) AS n, SUM(is_fraud) AS n_fraud
    FROM features
    GROUP BY step
),
cum AS (
    SELECT
        step, n, n_fraud,
        SUM(CASE WHEN step > 168 THEN n ELSE 0 END) OVER (ORDER BY step) * 1.0
            / SUM(CASE WHEN step > 168 THEN n ELSE 0 END) OVER ()  AS cum_share
    FROM per_step
)
SELECT
    step, n, n_fraud, cum_share,
    CASE
        WHEN step <= 168                                THEN 'warmup'
        WHEN cum_share <= {train_share}                 THEN 'train'
        WHEN cum_share <= {train_share} + {valid_share} THEN 'valid'
        ELSE 'test'
    END AS split
FROM cum;

CREATE OR REPLACE TABLE split_summary AS
SELECT
    split,
    MIN(step)                       AS first_step,
    MAX(step)                       AS last_step,
    SUM(n)                          AS n_transactions,
    SUM(n_fraud)                    AS n_fraud,
    (SELECT COUNT(DISTINCT i.incident_id)
       FROM fraud_incidents i
       JOIN features f USING (tx_id)
       JOIN split_by_step b USING (step)
      WHERE b.split = s.split)      AS n_incidents,
    ROUND(SUM(n_fraud) * 1.0 / SUM(n), 5) AS fraud_rate
FROM split_by_step s
GROUP BY split
ORDER BY first_step;
