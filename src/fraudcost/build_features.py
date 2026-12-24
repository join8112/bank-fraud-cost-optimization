"""Load the raw PaySim log into DuckDB, run the SQL layer, export the feature table.

    python -m fraudcost.build_features

Picks the real Kaggle file (PS_*.csv) in data/raw when it is there, otherwise the
simulator's PS_simulated_log.csv; FRAUD_SOURCE=kaggle or =simulated insists on one. Writes:
    data/fraud.duckdb                     the warehouse (git-ignored)
    data/processed/features.parquet       model table (git-ignored)
    reports/tables/{dq_summary,dq_balance_direction,split_summary,rule_performance}.csv
    reports/tables/data_source.json
"""
import json
import time

import duckdb

from .config import (DB_PATH, KAGGLE_DATASET, PROCESSED_DIR, RAW_DIR, RAW_SOURCE, SPLIT_SHARES,
                     SQL_DIR, TABLE_DIR)

SQL_FILES = [
    "staging/01_data_cleaning.sql",
    "features/02_feature_eng.sql",
    "rules/03_rule_engine.sql",
]


def find_raw_file(raw_dir=RAW_DIR, source=RAW_SOURCE):
    if source not in ("auto", "kaggle", "simulated"):
        raise SystemExit(f"FRAUD_SOURCE must be auto, kaggle or simulated, not {source!r}")
    sim = raw_dir / "PS_simulated_log.csv"
    real = [f for f in sorted(raw_dir.glob("*.csv")) if f != sim]
    if real and source != "simulated":
        return max(real, key=lambda f: f.stat().st_size), "kaggle"
    if sim.exists() and source != "kaggle":
        return sim, "simulated"
    wanted = "csv" if source == "auto" else f"{source} csv"
    raise SystemExit(f"No {wanted} in {raw_dir}. Run `make data` (Kaggle) or `make simulate` first.")


def run_sql(con, name, quiet=False):
    sql = (SQL_DIR / name).read_text()
    sql = sql.replace("{train_share}", str(SPLIT_SHARES[0])).replace("{valid_share}", str(SPLIT_SHARES[1]))
    t0 = time.time()
    con.execute(sql)
    if not quiet:
        print(f"  {name:<32} {time.time() - t0:6.1f}s")


def main():
    raw, source = find_raw_file()
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"source: {source} ({raw.name})")

    con = duckdb.connect(str(DB_PATH))
    con.execute("SET preserve_insertion_order = true")
    # rowid follows insertion order, which is file order: that is tx_id
    con.execute(f"CREATE OR REPLACE TABLE raw_file AS SELECT * FROM read_csv('{raw.as_posix()}', header = true)")
    con.execute("CREATE OR REPLACE TABLE raw_transactions AS SELECT rowid + 1 AS tx_id, * FROM raw_file")
    con.execute("DROP TABLE raw_file")
    n = con.execute("SELECT COUNT(*) FROM raw_transactions").fetchone()[0]
    print(f"  loaded {n:,} rows")

    for f in SQL_FILES:
        run_sql(con, f)

    # ---- checks: grain, order and no fraud outside the scored types -------------
    checks = con.execute("""
        SELECT
            (SELECT COUNT(*) - COUNT(DISTINCT tx_id) FROM features)                       AS dup_tx_id,
            (SELECT COUNT(*) FROM (SELECT step < LAG(step) OVER (ORDER BY tx_id) AS back
                                   FROM stg_transactions) WHERE back)                     AS steps_out_of_order,
            (SELECT SUM(is_fraud) FROM stg_transactions
              WHERE tx_type NOT IN ('TRANSFER', 'CASH_OUT'))                              AS fraud_outside_scope,
            (SELECT COUNT(*) FROM features) - (SELECT COUNT(*) FROM rule_hits)            AS rule_rows_missing,
            (SELECT SUM(is_fraud) FROM features) - (SELECT COUNT(*) FROM fraud_incidents) AS fraud_without_incident,
            -- the event clock step * 10,000,000 + tx_id only works below that many rows
            (SELECT COUNT(*) FROM stg_transactions WHERE tx_id >= 10000000)               AS tx_id_too_large
    """).df().iloc[0].to_dict()
    print("  checks:", checks)
    assert all(checks[c] == 0 for c in ("dup_tx_id", "rule_rows_missing", "fraud_without_incident",
                                        "tx_id_too_large")), checks
    if checks["steps_out_of_order"]:
        print("  warning: file is not sorted by step; event order inside an hour may be approximate")

    con.execute(f"""
        COPY (
            SELECT f.*, s.split, r.incident_id, r.rule_action,
                   r.r1_drain_to_new_payee, r.r2_matched_cashout,
                   r.r3_large_night_transfer, r.r4_drains_balance
            FROM features f
            JOIN split_by_step s USING (step)
            JOIN rule_hits r USING (tx_id)
            ORDER BY f.tx_id
        ) TO '{(PROCESSED_DIR / "features.parquet").as_posix()}' (FORMAT parquet)
    """)
    for t in ["dq_summary", "dq_balance_direction", "split_summary", "rule_performance"]:
        con.execute(f"SELECT * FROM {t}").df().to_csv(TABLE_DIR / f"{t}.csv", index=False)
    print(con.execute("SELECT * FROM split_summary").df().to_string(index=False))
    (TABLE_DIR / "data_source.json").write_text(json.dumps(
        {"source": source, "file": raw.name, "n_rows": int(n),
         "kaggle_dataset": KAGGLE_DATASET if source == "kaggle" else None}, indent=2))
    con.close()


if __name__ == "__main__":
    main()
