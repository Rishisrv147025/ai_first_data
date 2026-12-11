```python
"""
silver_deposits.py
Silver Layer - Reads validated records from finance.deposits (single batch selected by
ingestion_timestamp runtime argument), applies business transformations, and appends to
finance.deposits_silver on Snowflake.

Pipeline order: Bronze -> Data Validation -> Silver (this script) -> Gold
Source: finance.deposits  (validated staging table from raw_data_validation.py)
Target: finance.deposits_silver (Snowflake)
Write mode: append - accumulates monthly loads to preserve history

Design notes:
  - The source is read with spark.table("finance.deposits"). The Spark session must be
    configured with a catalog that resolves finance.deposits (Snowflake catalog).
  - The date source column is deposit_timestamp, hard-coded as col("deposit_timestamp") in
    both to_date() calls, as required by the SILVER template. deposit_timestamp and
    ingestion_timestamp are upstream columns of finance.deposits. They are not listed in the
    Source-to-Target Mapping Document. The mapping document must be updated to list them.
  - Two patterns are tried on deposit_timestamp: "yyyy-MM-dd HH:mm:ss" and "yyyy-MM-dd",
    so date-only values do not become NULL.
  - Orchestrator contract: sys.argv[1] is the batch ingestion_timestamp to load (required).
    It is cast explicitly with to_timestamp() and the selected row count is logged. An empty
    batch stops the run.
  - Snowflake has no partitionBy. deposit_date clustering is applied with
    ALTER TABLE ... CLUSTER BY (deposit_date) through snowflake-connector-python, after a
    successful append. The statement is safe to re-run.
  - Post-transformation checks run before the append. Rows are never dropped. If the count of
    NULL deposit_date rows exceeds MAX_NULL_DEPOSIT_DATE_ROWS, the run stops before the append.
"""

import os
import sys

import snowflake.connector
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, coalesce, lit, regexp_replace, to_date, to_timestamp
from pyspark.sql.types import DecimalType

# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------
SNOWFLAKE_FORMAT = "net.snowflake.spark.snowflake"
BATCH_TS_FORMAT = "yyyy-MM-dd HH:mm:ss"
MAX_NULL_DEPOSIT_DATE_ROWS = 0
CLUSTER_BY_DDL = "ALTER TABLE finance.deposits_silver CLUSTER BY (deposit_date)"


def build_sf_options():
    """Build Snowflake connection options from environment variables (secrets store)."""
    return {
        "sfURL": os.environ["SNOWFLAKE_URL"],
        "sfUser": os.environ["SNOWFLAKE_USER"],
        "sfPassword": os.environ["SNOWFLAKE_PASSWORD"],
        "sfDatabase": os.environ["SNOWFLAKE_DATABASE"],
        "sfSchema": os.environ["SNOWFLAKE_SCHEMA"],
        "sfWarehouse": os.environ["SNOWFLAKE_WAREHOUSE"],
        "sfRole": os.environ["SNOWFLAKE_ROLE"],
    }


def run_cluster_ddl(sf_options, sql_statement):
    """
    Execute the clustering DDL with snowflake-connector-python.
    Runs only after a successful append. Failures are reported clearly.
    """
    conn = None
    try:
        conn = snowflake.connector.connect(
            user=sf_options["sfUser"],
            password=sf_options["sfPassword"],
            host=sf_options["sfURL"],
            database=sf_options["sfDatabase"],
            schema=sf_options["sfSchema"],
            warehouse=sf_options["sfWarehouse"],
            role=sf_options["sfRole"],
        )
        cursor = conn.cursor()
        try:
            cursor.execute(sql_statement)
        finally:
            cursor.close()
    except snowflake.connector.errors.Error as exc:
        raise RuntimeError(f"Clustering DDL failed: {sql_statement}") from exc
    finally:
        if conn is not None:
            conn.close()


def main():
    # -----------------------------------------------------------------------
    # Initialise SparkSession
    # -----------------------------------------------------------------------
    spark = SparkSession.builder \
        .appName("SilverDepositsTransformation") \
        .getOrCreate()

    silver_df = None

    try:
        # -------------------------------------------------------------------
        # Runtime parameter: batch ingestion_timestamp to load (required)
        # -------------------------------------------------------------------
        if len(sys.argv) < 2:
            raise ValueError("Missing runtime argument: batch ingestion_timestamp")

        batch_ingestion_ts_str = sys.argv[1]

        # -------------------------------------------------------------------
        # Step 1: Read validated records from finance.deposits
        # Silver reads the validated table - NOT finance.deposits_raw.
        # -------------------------------------------------------------------
        validated_df = spark.table("finance.deposits")

        # Snowflake returns unquoted identifiers in upper case. Normalise to lower case
        # so that the column references below match the mapping document.
        validated_df = validated_df.toDF(*[c.lower() for c in validated_df.columns])

        # -------------------------------------------------------------------
        # Step 2: Filter to the batch identified by the runtime argument
        # The string argument is cast explicitly with to_timestamp() so that
        # no implicit string-to-timestamp conversion is relied on.
        # -------------------------------------------------------------------
        batch_ingestion_ts = to_timestamp(lit(batch_ingestion_ts_str), BATCH_TS_FORMAT)
        latest_df = validated_df.filter(
            col("ingestion_timestamp") == batch_ingestion_ts
        )

        # Log the selected row count so that an empty batch is detected.
        batch_row_count = latest_df.count()
        print(f"Rows selected for batch {batch_ingestion_ts_str}: {batch_row_count}")
        if batch_row_count == 0:
            raise ValueError(
                f"No rows found in finance.deposits for ingestion_timestamp "
                f"'{batch_ingestion_ts_str}'. Check the value and the format "
                f"'{BATCH_TS_FORMAT}'."
            )

        # -------------------------------------------------------------------
        # Step 3: Fail fast if the required source date column is absent
        # -------------------------------------------------------------------
        if "deposit_timestamp" not in latest_df.columns:
            raise ValueError(
                "Required source column 'deposit_timestamp' is missing from finance.deposits"
            )

        # -------------------------------------------------------------------
        # Step 4: Transform (a) - derive deposit_date as DateType
        # to_date() input is col("deposit_timestamp") in both calls. coalesce()
        # returns the first pattern that parses, so date-only values do not
        # produce NULL.
        # -------------------------------------------------------------------
        transformed_df = latest_df.withColumn(
            "deposit_date",
            coalesce(
                to_date(col("deposit_timestamp"), "yyyy-MM-dd HH:mm:ss"),
                to_date(col("deposit_timestamp"), "yyyy-MM-dd")
            )
        )

        # -------------------------------------------------------------------
        # Step 5: Transform (b) - clean amount and cast to DecimalType(18,2)
        # Strips currency symbols, commas and spaces, then casts to
        # DecimalType(18,2), which enforces scale 2.
        # -------------------------------------------------------------------
        transformed_df = transformed_df.withColumn(
            "amount",
            regexp_replace(col("amount"), r"[^0-9.\-]", "").cast(DecimalType(18, 2))
        )

        # -------------------------------------------------------------------
        # Step 6: Select the target schema from the mapping document
        # String columns are carried through unchanged. email_address is aliased
        # to email.
        # -------------------------------------------------------------------
        silver_df = transformed_df.select(
            col("deposit_id"),
            col("account_id"),
            col("account_number"),
            col("phone_number"),
            col("email_address").alias("email"),
            col("branch_id"),
            col("deposit_date"),
            col("amount")
        )

        # -------------------------------------------------------------------
        # Step 7: Post-transformation checks (no rows dropped)
        # A threshold check stops the run before the append if NULL deposit_date
        # rows exceed MAX_NULL_DEPOSIT_DATE_ROWS.
        # -------------------------------------------------------------------
        silver_df.cache()
        total_rows = silver_df.count()

        null_deposit_date_rows = silver_df.where(col("deposit_date").isNull()).count()
        null_amount_rows = silver_df.where(col("amount").isNull()).count()

        print(f"Rows to append to finance.deposits_silver : {total_rows}")
        print(f"WARNING - rows with NULL deposit_date     : {null_deposit_date_rows}")
        print(f"WARNING - rows with NULL amount           : {null_amount_rows}")

        if null_deposit_date_rows > MAX_NULL_DEPOSIT_DATE_ROWS:
            raise ValueError(
                f"NULL deposit_date rows ({null_deposit_date_rows}) exceed threshold "
                f"({MAX_NULL_DEPOSIT_DATE_ROWS}). Append blocked."
            )

        if len(silver_df.columns) != 8:
            raise ValueError(
                f"Silver schema mismatch: expected 8 columns, found {len(silver_df.columns)}"
            )

        # -------------------------------------------------------------------
        # Step 8: Append transformed data to Snowflake table finance.deposits_silver
        # Mode is "append" - Silver accumulates month-on-month, matching Bronze.
        # Overwrite is forbidden because it would erase previous months' history.
        # -------------------------------------------------------------------
        sf_options = build_sf_options()

        silver_df.write \
            .format(SNOWFLAKE_FORMAT) \
            .options(**sf_options) \
            .option("dbtable", "finance.deposits_silver") \
            .mode("append") \
            .save()

        print(f"Silver transformation complete. Records appended: {total_rows}")

        # -------------------------------------------------------------------
        # Step 9: Apply clustering on deposit_date (Snowflake equivalent of
        # partitionBy). Runs only after a successful append.
        # -------------------------------------------------------------------
        run_cluster_ddl(sf_options, CLUSTER_BY_DDL)
        print("Clustering applied: finance.deposits_silver CLUSTER BY (deposit_date)")

    finally:
        # Release the cached DataFrame and the Spark session even if a step fails.
        if silver_df is not None:
            silver_df.unpersist()
        spark.stop()


if __name__ == "__main__":
    main()
```