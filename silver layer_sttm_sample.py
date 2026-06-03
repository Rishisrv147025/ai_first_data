"""
silver_deposits.py
Silver Layer — Reads from finance.deposits (clean validated records, latest batch),
applies business transformations, and appends to finance.deposits_silver.

Pipeline order: Bronze → Data Validation → Silver (this script) → Gold
Source: finance.deposits  (validated staging table from raw_data_validation.py)
Target: finance.deposits_silver, finance.customers_silver
Write mode: append — accumulates monthly loads to preserve history
"""

import sys
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, max as spark_max,
    regexp_replace, to_date, current_timestamp
)
from pyspark.sql.types import DecimalType, StringType

# ---------------------------------------------------------------------------
# Initialise SparkSession
# ---------------------------------------------------------------------------
spark = SparkSession.builder \
    .appName("SilverDepositsTransformation") \
    .getOrCreate()

# ---------------------------------------------------------------------------
# Step 1: Read clean validated records from finance.deposits
# This table contains only records that passed all 7 Data Validation rules.
# Silver must read from finance.deposits — NOT from finance.deposits_raw.
# Pipeline order enforced: Validation happens before Transformation.
# ---------------------------------------------------------------------------
validated_df = spark.table("finance.deposits")

# ---------------------------------------------------------------------------
# Step 2: Filter to the latest ingestion batch only
# Ensures only the most recently loaded month's records are processed.
# ingestion_timestamp was added at Bronze layer and carried through validation.
# ---------------------------------------------------------------------------
latest_ts = validated_df.select(spark_max("ingestion_timestamp")).first()[0]

if latest_ts is None:
    print("WARNING: No records found in finance.deposits. Exiting.")
    spark.stop()
    sys.exit(0)

latest_df = validated_df.filter(col("ingestion_timestamp") == latest_ts)

# ---------------------------------------------------------------------------
# Step 3: Select only the columns needed for the two silver target tables
# Source columns: deposit_id, account_id, account_number, first_name,
# last_name, phone_number, email, address_1, address_2, city, zipcode,
# branch_id, deposit_timestamp, amount
# ---------------------------------------------------------------------------
selected_df = latest_df.select(
    col("deposit_id"),
    col("account_id"),
    col("account_number"),
    col("first_name"),
    col("last_name"),
    col("phone_number"),
    col("email"),
    col("address_1"),
    col("address_2"),
    col("city"),
    col("zipcode"),
    col("branch_id"),
    col("deposit_timestamp"),
    col("amount")
)

# ---------------------------------------------------------------------------
# Step 4: Apply transformation TR002 on branch_id
# Trim the first character (e.g. 'B') and retain only the numerical code
# as string. Use regexp_replace to strip the leading letter character,
# handling variable-length branch_ids robustly.
# Result aliased as branch_code (string type per mapping T0027).
# ---------------------------------------------------------------------------
transformed_df = selected_df.withColumn(
    "branch_code",
    regexp_replace(col("branch_id"), r"^[A-Za-z]", "").cast(StringType())
)

# ---------------------------------------------------------------------------
# Step 5: Apply transformation TR003 on deposit_timestamp
# Convert deposit_timestamp string into date type using to_date().
# The source column is ALWAYS "deposit_timestamp" — never "deposit_date",
# "Deposit_date", "Deposit_timestamp" or any other variation.
# Result stored in new column "deposit_date".
# IMPORTANT: input to to_date() must always be col("deposit_timestamp").
# Note: Mapping T0028 specifies target type as string, so we cast the
# date result back to StringType to match the mapping document.
# The resulting format is 'yyyy-MM-dd' matching sample value '2026-04-20'.
# ---------------------------------------------------------------------------
transformed_df = transformed_df.withColumn(
    "deposit_date",
    to_date(col("deposit_timestamp"), "yyyy-MM-dd HH:mm:ss").cast(StringType())
)

# ---------------------------------------------------------------------------
# Step 6: Apply transformation TR001 on amount
# Remove '$' prefix and commas using regexp_replace, then cast to
# DecimalType(18,2). Result stored in column "deposit_amount" (per mapping T0029).
# ---------------------------------------------------------------------------
transformed_df = transformed_df.withColumn(
    "deposit_amount",
    regexp_replace(regexp_replace(col("amount"), r"\$", ""), ",", "").cast(DecimalType(18, 2))
)

# ---------------------------------------------------------------------------
# Step 7: Build deposits_silver DataFrame
# Schema per Table Attributes sheet (T0025-T0029) — exactly 5 columns:
#   deposit_id (string), account_id (string), branch_code (string),
#   deposit_date (string), deposit_amount (decimal)
# Note: account_number, phone_number, email belong to customers_silver only.
# ---------------------------------------------------------------------------
deposits_silver_df = transformed_df.select(
    col("deposit_id").cast(StringType()),
    col("account_id").cast(StringType()),
    col("branch_code").cast(StringType()),
    col("deposit_date").cast(StringType()),
    col("deposit_amount")
)

# ---------------------------------------------------------------------------
# Step 8: Build customers_silver DataFrame
# Schema per mapping document (T0015-T0024):
#   account_id (string), account_number (string), first_name (string),
#   last_name (string), phone_number (string), email (string),
#   address_1 (string), address_2 (string), city (string), zipcode (string)
# ---------------------------------------------------------------------------
customers_silver_df = transformed_df.select(
    col("account_id").cast(StringType()),
    col("account_number").cast(StringType()),
    col("first_name").cast(StringType()),
    col("last_name").cast(StringType()),
    col("phone_number").cast(StringType()),
    col("email").cast(StringType()),
    col("address_1").cast(StringType()),
    col("address_2").cast(StringType()),
    col("city").cast(StringType()),
    col("zipcode").cast(StringType())
)

# ---------------------------------------------------------------------------
# Step 9: Write deposits_silver DataFrame to finance.deposits_silver
# Mode is "append" — Silver accumulates month-on-month, matching Bronze.
# Overwrite is FORBIDDEN — it would erase all previous months' history.
# Partitioned by deposit_date for query performance.
# ---------------------------------------------------------------------------
deposits_silver_df.write \
    .format("delta") \
    .mode("append") \
    .partitionBy("deposit_date") \
    .saveAsTable("finance.deposits_silver")

print("Silver deposits transformation complete.")

# ---------------------------------------------------------------------------
# Step 10: Write customers_silver DataFrame to finance.customers_silver
# Mode is "append" — accumulates month-on-month.
# Partitioned by account_id for query performance.
# ---------------------------------------------------------------------------
customers_silver_df.write \
    .format("delta") \
    .mode("append") \
    .partitionBy("account_id") \
    .saveAsTable("finance.customers_silver")

print("Silver customers transformation complete.")

spark.stop()