```python
"""
silver_deposits.py
Silver Layer: reads validated records from finance.deposits (latest ingestion batch only),
applies business transformations, deduplicates on customer_id within the batch (keeps the
most recent deposit per customer_id), excludes deposit_ids already present in the target,
and appends new records to finance.deposits_silver.

Pipeline order : Bronze -> Data Validation -> Silver (this script) -> Gold
Source         : finance.deposits (validated staging table from raw_data_validation.py)
Target         : finance.deposits_silver (Delta on Databricks)
Dedup key      : customer_id
Dedup scope    : current batch only. Duplicates across previously loaded months are NOT
                 removed. This scope must be recorded in the source-to-target mapping.
Null key policy: rows with a null customer_id are NOT deduplicated. They pass through
                 untouched and are counted in the audit log.
Carried-through columns (not in Silver output):
                 ingestion_timestamp - batch selection only (audit column from Bronze)
                 customer_id         - dedup key only
Write mode     : append, partitioned by deposit_date, to preserve monthly history
Output schema  : deposit_id, account_id, account_number, phone_number, email, branch_id,
                 deposit_date, amount
"""

from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import (
    col, lit, max as spark_max, regexp_replace, row_number, to_date, when
)
from pyspark.sql.types import (
    DateType, DecimalType, LongType, NumericType, StringType, TimestampType
)

# ---------------------------------------------------------------------------
# Initialise SparkSession
# On Databricks, reuse the active session provided by the runtime. Fall back to
# the builder only when no active session exists (for example, local testing).
# ---------------------------------------------------------------------------
spark = SparkSession.getActiveSession() or SparkSession.builder \
    .appName("SilverDepositsTransformation") \
    .getOrCreate()

SOURCE_TABLE = "finance.deposits"
TARGET_TABLE = "finance.deposits_silver"
DEDUP_KEY = "customer_id"


def main() -> None:
    # -----------------------------------------------------------------------
    # Step 1: Read clean validated records from finance.deposits
    # Silver reads only the validated table, never finance.deposits_raw.
    # -----------------------------------------------------------------------
    validated_df = spark.table(SOURCE_TABLE)

    # Fail fast if the deduplication key is missing. Silently skipping the
    # dedup would violate the requested behaviour.
    # customer_id must also be carried forward by raw_data_validation.py and
    # documented in the mapping document.
    if DEDUP_KEY not in validated_df.columns:
        raise ValueError(
            f"Deduplication key '{DEDUP_KEY}' not found in {SOURCE_TABLE}. "
            f"Add it to the source-to-target mapping and the validated table before running Silver."
        )

    # -----------------------------------------------------------------------
    # Step 2: Filter to the latest ingestion batch only
    # ingestion_timestamp was added at Bronze and carried through validation.
    # It is used only for batch selection and is not written to Silver.
    # -----------------------------------------------------------------------
    latest_ts = validated_df.select(spark_max("ingestion_timestamp")).first()[0]

    if latest_ts is None:
        print(f"WARNING: No records found in {SOURCE_TABLE}. Nothing to process.")
        return

    latest_df = validated_df.filter(col("ingestion_timestamp") == latest_ts).cache()

    # Row count reconciliation: log the batch size read from the validated table.
    # Validation has already removed invalid rows upstream, so this count is the
    # reference for the Silver audit trail.
    batch_rows_read = latest_df.count()
    print(f"Reconciliation: rows read from {SOURCE_TABLE} for batch {latest_ts}: {batch_rows_read}")

    # -----------------------------------------------------------------------
    # Step 3: Business transformation (a) - deposit_date
    # Source column is always "deposit_timestamp".
    # A string is parsed with the explicit format.
    # A timestamp or date column is converted without a format.
    # -----------------------------------------------------------------------
    deposit_ts_type = latest_df.schema["deposit_timestamp"].dataType

    if isinstance(deposit_ts_type, (TimestampType, DateType)):
        deposit_date_expr = to_date(col("deposit_timestamp"))
    else:
        deposit_date_expr = to_date(col("deposit_timestamp"), "yyyy-MM-dd HH:mm:ss")

    transformed_df = latest_df.withColumn("deposit_date", deposit_date_expr)

    # -----------------------------------------------------------------------
    # Step 4: Business transformation (b) - amount
    # Strip '$' and thousands separators, then cast to DecimalType(18,2).
    # -----------------------------------------------------------------------
    transformed_df = transformed_df.withColumn(
        "amount",
        regexp_replace(col("amount"), r"[$,]", "").cast(DecimalType(18, 2))
    )

    # -----------------------------------------------------------------------
    # Step 5: account_number normalisation
    # If the upstream column was inferred as numeric (for example, a double
    # such as 4332181960.0), cast to LongType first so that no '.0' suffix is
    # carried into the string identifier. A string column is kept as-is so
    # leading zeros are preserved.
    # -----------------------------------------------------------------------
    account_number_type = transformed_df.schema["account_number"].dataType

    if isinstance(account_number_type, NumericType):
        account_number_expr = col("account_number").cast(LongType()).cast(StringType())
    else:
        account_number_expr = col("account_number").cast(StringType())

    transformed_df = transformed_df.withColumn("account_number", account_number_expr)

    # -----------------------------------------------------------------------
    # Step 6: Deduplicate on customer_id within the batch
    # Keep the most recent deposit per customer_id. The deposit_id tiebreaker
    # makes the result deterministic.
    # Rows with a null customer_id are forced to rank 1 so they are retained
    # untouched. They are never collapsed into a single row.
    # Audit counts are produced with count() actions over the cached ranked
    # DataFrame. No groupBy() or agg() is used.
    # -----------------------------------------------------------------------
    dedup_window = Window.partitionBy(DEDUP_KEY).orderBy(
        col("deposit_timestamp").desc(),
        col("deposit_id").asc()
    )

    ranked_df = transformed_df.withColumn(
        "_rn",
        when(col(DEDUP_KEY).isNull(), lit(1))
        .otherwise(row_number().over(dedup_window))
    ).cache()

    # Each count() reuses the cached ranked_df
    input_rows = ranked_df.count()
    null_key_rows = ranked_df.filter(col(DEDUP_KEY).isNull()).count()
    dedup_removed_rows = ranked_df.filter(col("_rn") > 1).count()

    deduped_df = ranked_df.filter(col("_rn") == 1).drop("_rn")

    print(f"Dedup on {DEDUP_KEY} (batch scope): input rows={input_rows}, "
          f"null {DEDUP_KEY} rows passed through={null_key_rows}, "
          f"duplicate rows removed={dedup_removed_rows}")

    # -----------------------------------------------------------------------
    # Step 7: Select and enforce the target schema (8 columns from mapping)
    # customer_id and ingestion_timestamp are used only for dedup and batch
    # selection and are not part of the Silver output.
    # -----------------------------------------------------------------------
    silver_df = deduped_df.select(
        col("deposit_id").cast(StringType()),
        col("account_id").cast(StringType()),
        col("account_number").cast(StringType()),
        col("phone_number").cast(StringType()),
        col("email_address").cast(StringType()).alias("email"),
        col("branch_id").cast(StringType()),
        col("deposit_date").cast(DateType()),
        col("amount")
    )

    # -----------------------------------------------------------------------
    # Step 8: Idempotency guard
    # If the target table exists, exclude deposit_ids already loaded to Silver.
    # left_anti keeps only left-side rows with no match on the right side, so
    # re-running the same batch appends nothing.
    # -----------------------------------------------------------------------
    if spark.catalog.tableExists(TARGET_TABLE):
        existing_ids_df = spark.table(TARGET_TABLE).select("deposit_id")
        new_df = silver_df.join(existing_ids_df, on="deposit_id", how="left_anti")
    else:
        new_df = silver_df

    new_df = new_df.cache()

    # -----------------------------------------------------------------------
    # Step 9: Count once and reuse the value
    # -----------------------------------------------------------------------
    records_to_write = new_df.count()

    if records_to_write == 0:
        print(f"No new records to append to {TARGET_TABLE}. Batch already loaded.")
        new_df.unpersist()
        ranked_df.unpersist()
        latest_df.unpersist()
        return

    # -----------------------------------------------------------------------
    # Step 10: Append to finance.deposits_silver (Delta) partitioned by deposit_date
    # Mode is append. Overwrite would erase previous months' history.
    # -----------------------------------------------------------------------
    new_df.write \
        .format("delta") \
        .mode("append") \
        .partitionBy("deposit_date") \
        .saveAsTable(TARGET_TABLE)

    print(f"Silver transformation complete. Records appended to {TARGET_TABLE}: {records_to_write}")

    new_df.unpersist()
    ranked_df.unpersist()
    latest_df.unpersist()


if __name__ == "__main__":
    main()
```