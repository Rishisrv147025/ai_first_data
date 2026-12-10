```python
"""
bronze_deposits.py
Bronze Layer — Reads deposits.csv from ADLS and ingests raw data into finance.deposits_raw.
No transformations applied. Data persists as-is from source.
"""

import sys
import logging

from pyspark.sql import SparkSession
from pyspark.sql.functions import current_timestamp
from pyspark.sql.utils import AnalysisException

# ---------------------------------------------------------------------------
# Logging configuration
# Structured log output so failures are visible in Databricks job runs.
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger("bronze_deposits")

# ---------------------------------------------------------------------------
# Source location configuration
# Storage account, container and base folder are held in one place so the
# ADLS path is never hardcoded in more than one location.
# ---------------------------------------------------------------------------
SOURCE_CONFIG = {
    "storage_account": "depositaccount.dfs.core.windows.net",
    "container": "dev",
    "base_folder": "deposits/monthly",
    "file_name": "deposits.csv",
}

# ---------------------------------------------------------------------------
# Runtime parameter: monthly folder name, e.g. "jan_2026", "feb_2026"
# Fail fast if the parameter is missing or empty (execution plan step 1).
# ---------------------------------------------------------------------------
if len(sys.argv) < 2 or not sys.argv[1].strip():
    logger.error("mon_yyyy runtime parameter is missing or empty. Usage: bronze_deposits.py <mon_yyyy>")
    sys.exit(1)

mon_yyyy = sys.argv[1].strip()

# ---------------------------------------------------------------------------
# Step 1: Construct ADLS source path from config and runtime parameter
# Built once here so both the read and the error logging use the same value.
# Resolves to abfss://<container>@<storage_account>/<base_folder>/<mon_yyyy>/deposits.csv
# ---------------------------------------------------------------------------
source_path = (
    f"abfss://{SOURCE_CONFIG['container']}@{SOURCE_CONFIG['storage_account']}"
    f"/{SOURCE_CONFIG['base_folder']}/{mon_yyyy}/{SOURCE_CONFIG['file_name']}"
)

# Expected source attributes from the source-to-target mapping document.
expected_source_columns = [
    "Customer_name",
    "Customer_id",
    "Deposit_id",
    "Account_id",
    "Account_number",
    "Email_address",
    "Branch_id",
    "Phone_number",
    "Deposit_timestamp",
    "Amount",
]

spark = None

try:
    # -----------------------------------------------------------------------
    # Initialise SparkSession
    # -----------------------------------------------------------------------
    spark = SparkSession.builder \
        .appName("BronzeDepositsIngestion") \
        .getOrCreate()

    logger.info("Reading source file: %s", source_path)

    # -----------------------------------------------------------------------
    # Step 2: Read CSV from ADLS cloud location
    # header=true       : first row holds the source attribute names from the mapping document
    # inferSchema=false : every column is loaded as a raw string so no source value
    #                     (e.g. Account_number '4332181960.0', Amount '$495.39') is altered
    #                     by type inference. Type handling is deferred to Validation/Silver.
    # A missing folder/file surfaces as AnalysisException and is reported clearly.
    # -----------------------------------------------------------------------
    try:
        raw_df = spark.read \
            .option("header", "true") \
            .option("inferSchema", "false") \
            .csv(source_path)
    except AnalysisException as read_error:
        logger.error(
            "Failed to read source file for period '%s' at path '%s'. "
            "Verify the monthly folder and %s exist. Details: %s",
            mon_yyyy, source_path, SOURCE_CONFIG["file_name"], read_error
        )
        raise

    # -----------------------------------------------------------------------
    # Step 3: Verify the loaded DataFrame contains the 10 source attributes
    # from the source-to-target mapping document. Schema check only, no data change.
    # -----------------------------------------------------------------------
    missing_columns = [c for c in expected_source_columns if c not in raw_df.columns]
    if missing_columns:
        raise ValueError(
            f"Bronze schema check failed for period '{mon_yyyy}'. "
            f"Missing source columns: {missing_columns}"
        )

    # -----------------------------------------------------------------------
    # Step 3a: Reject an empty source file (header-only or zero data rows).
    # take(1) is used instead of count() to avoid a full scan.
    # -----------------------------------------------------------------------
    if len(raw_df.take(1)) == 0:
        raise ValueError(
            f"Source file for period '{mon_yyyy}' contains no data rows: {source_path}"
        )

    # -----------------------------------------------------------------------
    # Step 4: Add ingestion_timestamp system column
    # Records when each record was loaded into the Bronze table (lineage / audit).
    # This is the ONLY transformation permitted at Bronze.
    # -----------------------------------------------------------------------
    raw_df = raw_df.withColumn("ingestion_timestamp", current_timestamp())

    # -----------------------------------------------------------------------
    # Step 5: Capture the number of records to be appended for operational
    # monitoring. Counted on the unfiltered DataFrame before the write, so no
    # filter() is applied at this layer.
    # -----------------------------------------------------------------------
    records_to_load = raw_df.count()

    # -----------------------------------------------------------------------
    # Step 6: Append raw records into finance.deposits_raw
    # Mode is "append" — every monthly load accumulates in the Bronze table.
    # No partitioning, no deduplication, no filtering at this layer.
    # -----------------------------------------------------------------------
    try:
        raw_df.write \
            .mode("append") \
            .saveAsTable("finance.deposits_raw")
    except Exception as write_error:
        logger.error(
            "Failed to append records into finance.deposits_raw for period '%s'. Details: %s",
            mon_yyyy, write_error
        )
        raise

    # -----------------------------------------------------------------------
    # Step 7: Log the load outcome for operational monitoring
    # -----------------------------------------------------------------------
    logger.info(
        "Bronze ingestion complete for period '%s'. Records appended to finance.deposits_raw: %d",
        mon_yyyy, records_to_load
    )

except SystemExit:
    raise
except Exception as ingestion_error:
    logger.exception(
        "Bronze ingestion FAILED for period '%s' (source: %s). Error: %s",
        mon_yyyy, source_path, ingestion_error
    )
    sys.exit(1)

finally:
    # -----------------------------------------------------------------------
    # Always release Spark resources, on success or failure
    # -----------------------------------------------------------------------
    if spark is not None:
        spark.stop()
```