"""
bronze_deposits.py
Bronze Layer — Reads deposits.csv from ADLS and ingests raw data into finance.deposit_raw.
No transformations applied. Data persists as-is from source.
"""

from pyspark.sql.functions import current_timestamp

# ---------------------------------------------------------------------------
# Runtime parameter: monthly folder name, e.g. "jan_2026", "feb_2026"
# Databricks uses dbutils.widgets for runtime parameters
# ---------------------------------------------------------------------------
dbutils.widgets.text("mon_yyyy", "")
mon_yyyy = dbutils.widgets.get("mon_yyyy")

# ---------------------------------------------------------------------------
# SparkSession: In Databricks, 'spark' is pre-existing in the notebook context.
# No explicit SparkSession creation needed — using the platform-managed session.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Step 1: Construct ADLS source path from runtime parameter
# Source file is placed monthly under folder naming convention "mon_yyyy"
# ---------------------------------------------------------------------------
source_path = (
    f"abfss://dev@depositaccount.dfs.core.windows.net"
    f"/deposits/monthly/{mon_yyyy}/deposits.csv"
)

# ---------------------------------------------------------------------------
# Step 2: Read CSV from ADLS cloud location
# All columns are ingested as-is — no type casting, no transformations
# inferSchema is set to false so all 14 source columns are read as strings
# Source columns: deposit_id, account_id, account_number, first_name,
#   last_name, phone_number, email, address_1, address_2, city, zipcode,
#   branch_id, deposit_timestamp, amount
# ---------------------------------------------------------------------------
raw_df = spark.read \
    .format("csv") \
    .option("header", "true") \
    .option("inferSchema", "false") \
    .load(source_path)

# ---------------------------------------------------------------------------
# Step 3: Select all 14 source columns exactly as they appear in the source file
# Defensive measure to ensure only expected columns are ingested and to
# document the expected schema from the source-to-target mapping document
# No renaming, no type changes — Bronze is a raw landing zone
# ---------------------------------------------------------------------------
raw_df = raw_df.select(
    "deposit_id",        # Unique identifier of the deposit transaction
    "account_id",        # Unique identifier of the account
    "account_number",    # Unique 16-digit number for fund transfers
    "first_name",        # First name of the customer
    "last_name",         # Last name of the customer
    "phone_number",      # Phone number of the customer
    "email",             # Email address of the customer
    "address_1",         # Address line 1 of the customer
    "address_2",         # Address line 2 of the customer
    "city",              # City name of the customer
    "zipcode",           # Zipcode address of the customer
    "branch_id",         # Unique alphanumeric code identifying a branch
    "deposit_timestamp", # Timestamp at which the deposit is made
    "amount"             # Dollar value of the amount deposited
)

# ---------------------------------------------------------------------------
# Step 4: Add ingestion_timestamp system column
# Records when the data was loaded into the Bronze table
# This is the ONLY withColumn allowed at Bronze layer
# ---------------------------------------------------------------------------
raw_df = raw_df.withColumn("ingestion_timestamp", current_timestamp())

# ---------------------------------------------------------------------------
# Step 5: Capture record count before writing for logging purposes
# This avoids a redundant DataFrame recomputation after the write action
# ---------------------------------------------------------------------------
record_count = raw_df.count()

# ---------------------------------------------------------------------------
# Step 6: Append raw records into finance.deposit_raw
# Mode is "append" — every monthly load accumulates in the Bronze table
# Format is Delta as required by Databricks platform
# Table reference uses 'finance.deposit_raw' (schema.table) compatible with
# Databricks Hive metastore. For Unity Catalog, use 'bankdb.finance.deposit_raw'.
# ---------------------------------------------------------------------------
raw_df.write \
    .format("delta") \
    .mode("append") \
    .saveAsTable("finance.deposit_raw")

print(f"Bronze ingestion complete for period: {mon_yyyy}. Records loaded: {record_count}")