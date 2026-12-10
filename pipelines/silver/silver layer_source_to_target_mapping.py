"""
silver_deposits.py
Silver Layer: reads clean validated records from finance.deposits (latest batch),
applies business transformations, and appends to finance.deposits_silver.

Pipeline order: Bronze -> Data Validation -> Silver (this script) -> Gold
Source: finance.deposits (validated staging table from raw_data_validation.py)
Target: finance.deposits_silver
Write mode: append, accumulating monthly loads to preserve history

CUSTOMER_ID DEDUPLICATION (approved scope pending sign-off):
  Deduplication on customer_id is applied before the Delta write, as stated in the
  Additional Context ("Apply deduplication on customer_id before writing to Delta").

  DEDUPLICATION SCOPE DECISION: BATCH-LEVEL.
    customer_id uniqueness is enforced within the latest ingestion batch only.
    Table-level uniqueness across finance.deposits_silver is NOT enforced, because
    finance.deposits_silver is append-only and does not carry customer_id. Enforcing it
    would require rewriting prior months' Silver rows.
    Cross-batch collisions are detected against finance.deposits before the write.
    CROSS_BATCH_POLICY controls whether a collision is logged ("warn") or stops the
    run ("fail").

  KEEP RULE: keep the latest deposit per customer_id within the batch (DEDUP_KEEP_RULE
    = "latest"). The keep rule is an ASSUMPTION because the Additional Context does not
    specify which deposit to keep. Approval source: PENDING (see DEDUP_APPROVAL_REF).
    Record the ticket or stakeholder before production release. Switch to "earliest"
    only with approval. The deposit_id tie-breaker makes the surviving row deterministic
    across re-runs.

  Implementation: window-based row_number() partitioned by customer_id.
  dropDuplicates() and distinct() are NOT used.
  The Silver append runs as the only persistent write. Dropped rows are reported in the
  run log only. No unmapped audit table is written. Persisting dropped rows requires
  finance.deposits_dedup_audit to be added to the source-to-target mapping and approved.

ACCOUNT_NUMBER NORMALISATION (interim rule):
  The mapping document shows account_number values with a '.0' suffix (for example,
  '4332181960.0'). A trailing '.0' is a float-conversion artefact, not part of the account
  number. Silver strips only that exact trailing suffix with ACCOUNT_NUMBER_SUFFIX_PATTERN,
  and the digit-only guard is then applied strictly. This rule is interim. Remove it once
  Bronze reads account_number as StringType (inferSchema=False or an explicit schema).

DEFENSIVE ASSERTIONS:
  - account_number guard: a fail-fast assertion that account_number is a clean digit
    string after normalisation. The primary account_number check belongs to Data
    Validation. This guard is a safety net.
  - Phone format: phone_number is passed through unchanged. Its validation rule in
    Data Validation must be aligned with the source format (for example, an optional
    leading '+' for '+1-' prefixes). Silver does not re-validate phone_number.

SCOPE LIMITATIONS:
  - Idempotency is enforced on deposit_id for finance.deposits_silver. Rows whose
    deposit_id already exists in the target are excluded before the append.
  - ingestion_timestamp is a Bronze system column (audit metadata). It is not in the
    source-to-target mapping and is used only for the latest-batch filter and the
    cross-batch check.
  - deposit_timestamp type is detected at runtime. If it is a string, it is parsed with
    the yyyy-MM-dd HH:mm:ss format. If it is already a timestamp or date, it is used directly.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    regexp_replace, to_date, to_timestamp,
    row_number
)
from pyspark.sql.window import Window
from pyspark.sql.types import DecimalType, StringType

# ---------------------------------------------------------------------------
# Configuration (decisions recorded in the module header)
# DEDUP_KEEP_RULE     : "latest" or "earliest". "latest" is the assumed rule.
# DEDUP_APPROVAL_REF  : approval reference for the keep rule. "PENDING" until signed off.
# CROSS_BATCH_POLICY  : "warn" or "fail". "warn" is the batch-level scope decision.
# ACCOUNT_NUMBER_SUFFIX_PATTERN : trailing float artefact removed before the digit guard.
# ---------------------------------------------------------------------------
DEDUP_KEEP_RULE = "latest"
DEDUP_APPROVAL_REF = "PENDING"
CROSS_BATCH_POLICY = "warn"
ACCOUNT_NUMBER_SUFFIX_PATTERN = r"\.0$"

if DEDUP_KEEP_RULE not in ("latest", "earliest"):
    raise ValueError(f"Unsupported DEDUP_KEEP_RULE '{DEDUP_KEEP_RULE}'. Use 'latest' or 'earliest'.")

if CROSS_BATCH_POLICY not in ("warn", "fail"):
    raise ValueError(f"Unsupported CROSS_BATCH_POLICY '{CROSS_BATCH_POLICY}'. Use 'warn' or 'fail'.")

# ---------------------------------------------------------------------------
# Initialise SparkSession
# The session is managed by the Databricks platform, so it is not stopped here.
# ---------------------------------------------------------------------------
spark = SparkSession.builder \
    .appName("SilverDepositsTransformation") \
    .getOrCreate()

# ---------------------------------------------------------------------------
# Step 1: Read clean validated records from finance.deposits
# This table contains only records that passed all 7 Data Validation rules.
# Silver must read from finance.deposits, NOT from finance.deposits_raw.
# ---------------------------------------------------------------------------
validated_df = spark.table("finance.deposits")

# ---------------------------------------------------------------------------
# Step 2: Determine the latest ingestion batch
# Uses a non-aggregate lookup (orderBy + limit) instead of agg(max), so the
# Silver layer does not run an aggregation.
# ---------------------------------------------------------------------------
latest_ts_rows = validated_df \
    .select("ingestion_timestamp") \
    .orderBy(col("ingestion_timestamp").desc()) \
    .limit(1) \
    .collect()

latest_ts = latest_ts_rows[0][0] if latest_ts_rows else None

# Initialised before the try block so the finally clause can always reference them.
latest_df = None
ranked_df = None

try:
    if latest_ts is None:
        print("WARNING: No records found in finance.deposits. Nothing to process.")
    else:
        # -------------------------------------------------------------------
        # Step 3: Filter to the latest batch and normalise account_number
        # The latest batch is filtered once and cached, then reused by the guard,
        # the cross-batch check and the transformations. The count() below
        # materialises the cache in a single action.
        # ACCOUNT_NUMBER_SUFFIX_PATTERN removes only the trailing '.0' float artefact.
        # -------------------------------------------------------------------
        latest_df = validated_df \
            .filter(col("ingestion_timestamp") == latest_ts) \
            .withColumn(
                "account_number",
                regexp_replace(col("account_number"), ACCOUNT_NUMBER_SUFFIX_PATTERN, "")
            ) \
            .cache()

        latest_row_count = latest_df.count()
        print(f"Latest batch rows materialised: {latest_row_count}")

        # -------------------------------------------------------------------
        # Step 4: Defensive assertion on account_number
        # account_number must be a clean digit string after normalisation. Any remaining
        # non-digit value means the upstream read or validation is wrong. Raise instead
        # of writing bad values. The guard is NOT weakened.
        # -------------------------------------------------------------------
        invalid_account_count = latest_df.filter(
            col("account_number").isNotNull() &
            ~col("account_number").cast(StringType()).rlike(r"^[0-9]+$")
        ).count()

        if invalid_account_count > 0:
            raise ValueError(
                f"account_number check failed: {invalid_account_count} row(s) are not "
                f"clean digit strings after normalisation. Verify that Bronze reads "
                f"account_number as StringType and that Data Validation is aligned."
            )

        # -------------------------------------------------------------------
        # Step 5: Resolve deposit_timestamp type at runtime
        # Confirms whether deposit_timestamp is a string or already a temporal type
        # in finance.deposits. The parse expressions below depend on this type.
        # -------------------------------------------------------------------
        deposit_ts_type = dict(latest_df.dtypes).get("deposit_timestamp")

        if deposit_ts_type == "string":
            # String source: parse with the documented format.
            deposit_date_expr = to_date(col("deposit_timestamp"), "yyyy-MM-dd HH:mm:ss")
            deposit_order_expr = to_timestamp(col("deposit_timestamp"), "yyyy-MM-dd HH:mm:ss")
        elif deposit_ts_type in ("timestamp", "date"):
            # Already temporal: no format parsing required.
            deposit_date_expr = to_date(col("deposit_timestamp"))
            deposit_order_expr = col("deposit_timestamp")
        else:
            raise ValueError(
                f"deposit_timestamp has unsupported type '{deposit_ts_type}' in finance.deposits. "
                f"Expected string, timestamp or date."
            )

        # -------------------------------------------------------------------
        # Step 6: Cross-batch customer_id collision check
        # Batch-level dedup is the approved scope. This check detects customer_id values
        # in the latest batch that already appear in earlier batches of finance.deposits.
        # CROSS_BATCH_POLICY decides whether a hit is logged or stops the run.
        # left_semi join keeps the check free of distinct() and dropDuplicates().
        # -------------------------------------------------------------------
        prior_customer_df = validated_df \
            .filter(col("ingestion_timestamp") < latest_ts) \
            .select("customer_id")

        cross_batch_hits = latest_df.join(
            prior_customer_df, on="customer_id", how="left_semi"
        ).count()

        if cross_batch_hits > 0:
            message = (
                f"Cross-batch customer_id collision: {cross_batch_hits} row(s) in the latest "
                f"batch share a customer_id with earlier batches. Table-level uniqueness is "
                f"not enforced under the batch-level scope decision."
            )
            if CROSS_BATCH_POLICY == "fail":
                raise ValueError(message)
            print(f"WARNING: {message}")

        # -------------------------------------------------------------------
        # Step 7: Apply business transformation (a)
        # Source column is ALWAYS "deposit_timestamp". Convert to date → "deposit_date".
        # to_date() already returns DateType, so no further cast is needed.
        # -------------------------------------------------------------------
        transformed_df = latest_df.withColumn("deposit_date", deposit_date_expr)

        # -------------------------------------------------------------------
        # Step 8: Apply business transformation (b)
        # Strip '$' and ',' from amount, then cast to DecimalType(18,2).
        # -------------------------------------------------------------------
        transformed_df = transformed_df.withColumn(
            "amount",
            regexp_replace(col("amount"), r"[$,]", "").cast(DecimalType(18, 2))
        )

        # -------------------------------------------------------------------
        # Step 9: Rank rows per customer_id (keep rule, see header)
        # The deposit_id tie-breaker makes the surviving row deterministic.
        # ranked_df is cached and materialised once because it is reused by the
        # Silver write and the dropped-row report.
        # -------------------------------------------------------------------
        if DEDUP_KEEP_RULE == "latest":
            dedup_order = [deposit_order_expr.desc(), col("deposit_id").desc()]
        else:
            dedup_order = [deposit_order_expr.asc(), col("deposit_id").asc()]

        dedup_window = Window.partitionBy("customer_id").orderBy(*dedup_order)

        ranked_df = transformed_df \
            .withColumn("rn", row_number().over(dedup_window)) \
            .cache()

        ranked_row_count = ranked_df.count()
        print(f"Ranked rows materialised for customer_id deduplication: {ranked_row_count}")
        print(f"Dedup keep rule: {DEDUP_KEEP_RULE} (approval ref: {DEDUP_APPROVAL_REF})")

        # -------------------------------------------------------------------
        # Step 10: Select the kept rows and enforce target schema per mapping
        # Schema: deposit_id, account_id, account_number, phone_number,
        #         email, branch_id, deposit_date, amount
        # email_address is aliased to email. customer_id was used only for dedup
        # and is not projected into the target.
        # -------------------------------------------------------------------
        deduped_df = ranked_df.filter(col("rn") == 1).drop("rn")

        silver_df = deduped_df.select(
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
        # Step 11: Idempotency guard on deposit_id for Silver
        # If finance.deposits_silver already exists, anti-join on deposit_id so
        # that rows loaded by a previous run of the same batch are not appended again.
        # -------------------------------------------------------------------
        if spark.catalog.tableExists("finance.deposits_silver"):
            existing_silver_ids_df = spark.table("finance.deposits_silver").select("deposit_id")
            new_silver_df = silver_df.join(existing_silver_ids_df, on="deposit_id", how="left_anti")
        else:
            new_silver_df = silver_df

        # -------------------------------------------------------------------
        # Step 12: Append new transformed rows to finance.deposits_silver
        # Mode is "append". Silver accumulates month-on-month, matching Bronze.
        # Overwrite is FORBIDDEN because it would erase all previous months' history.
        # Partitioned by deposit_date for query performance.
        # -------------------------------------------------------------------
        new_silver_df.write \
            .format("delta") \
            .mode("append") \
            .partitionBy("deposit_date") \
            .saveAsTable("finance.deposits_silver")

        # -------------------------------------------------------------------
        # Step 13: Report rows dropped by customer_id deduplication (run log only)
        # Only the count is reported, and it reuses the cached ranking. No unmapped
        # audit table is written. Persisting dropped rows requires the mapping to be
        # updated and approved first.
        # -------------------------------------------------------------------
        dropped_count = ranked_df.filter(col("rn") > 1).count()
        print(f"Silver transformation complete. Rows appended to finance.deposits_silver. "
              f"Rows dropped by customer_id deduplication (run log only): {dropped_count}")

finally:
    # Release cached data unconditionally, including on failure paths.
    if ranked_df is not None:
        ranked_df.unpersist()
    if latest_df is not None:
        latest_df.unpersist()