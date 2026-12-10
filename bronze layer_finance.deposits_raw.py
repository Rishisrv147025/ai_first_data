```python
"""
bronze_deposits.py
Bronze Layer — Reads deposits.csv from ADLS and ingests raw data into finance.deposits_raw.
No transformations applied. Data persists as-is from source.
"""

import logging
import re
import sys

from pyspark.dbutils import DBUtils
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import current_timestamp
from pyspark.sql.types import StructType, StructField, StringType

# ---------------------------------------------------------------------------
# Logging configuration
# Structured log output so failures are visible in Databricks job runs.
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("bronze_deposits")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASE_PATH = "abfss://dev@depositaccount.dfs.core.windows.net/deposits/monthly"
SOURCE_FILE_NAME = "deposits.csv"
TARGET_TABLE = "finance.deposits_raw"
MON_YYYY_PATTERN = r"[a-z]{3}_\d{4}"
# Batch key stored in the Delta commit metadata (userMetadata) of each load.
# It lives in the table transaction log, so the Bronze row schema stays exactly
# as mapped and no extra data column is introduced.
BATCH_KEY_PREFIX = "mon_yyyy="


# ---------------------------------------------------------------------------
# Custom exception for clear, catchable bronze ingestion failures
# ---------------------------------------------------------------------------
class BronzeIngestionError(Exception):
    """Raised when a Bronze ingestion step fails with a known, actionable cause."""


# ---------------------------------------------------------------------------
# Step 1: Parse and validate the runtime parameter mon_yyyy
# Missing or malformed values fail fast with a clear message.
# ---------------------------------------------------------------------------
def parse_mon_yyyy(argv: list) -> str:
    """Return the validated mon_yyyy folder name from command line arguments."""
    if len(argv) < 2:
        raise BronzeIngestionError(
            "Missing required argument mon_yyyy. Usage: bronze_deposits.py <mon_yyyy> "
            "(e.g. jan_2026)"
        )

    mon_yyyy = argv[1].strip()

    if not re.fullmatch(MON_YYYY_PATTERN, mon_yyyy):
        raise BronzeIngestionError(
            f"Invalid mon_yyyy value '{mon_yyyy}'. Expected format 'mon_yyyy' in lowercase "
            "(e.g. jan_2026)."
        )

    return mon_yyyy


# ---------------------------------------------------------------------------
# Step 2: Construct the ADLS source path from the validated parameter
# ---------------------------------------------------------------------------
def build_source_path(mon_yyyy: str) -> str:
    """Build the full abfss:// path to deposits.csv for the given month."""
    return f"{BASE_PATH}/{mon_yyyy}/{SOURCE_FILE_NAME}"


# ---------------------------------------------------------------------------
# Step 3: Verify the source file exists before reading from ADLS
# Uses Databricks dbutils.fs.ls on the parent folder (public API) instead of
# the private spark._jsc / spark._jvm gateway. A missing folder raises an
# exception, which is reported as a source-location failure.
# ---------------------------------------------------------------------------
def verify_source_exists(spark: SparkSession, source_path: str) -> None:
    """Raise BronzeIngestionError if the source CSV is not present in ADLS."""
    parent_path, file_name = source_path.rsplit("/", 1)

    try:
        dbutils = DBUtils(spark)
        folder_entries = dbutils.fs.ls(parent_path)
    except Exception as exc:
        # Storage access problems (auth, network, bad account, missing folder) surface here
        raise BronzeIngestionError(
            f"Unable to check source location '{parent_path}': {exc}"
        ) from exc

    file_found = any(entry.name == file_name for entry in folder_entries)

    if not file_found:
        raise BronzeIngestionError(f"Source file not found: {source_path}")


# ---------------------------------------------------------------------------
# Step 4: Idempotency check — has this mon_yyyy batch already been loaded?
# The batch key is written as userMetadata on every Delta commit to the Bronze
# table. Reading DESCRIBE HISTORY allows detecting a prior successful load of
# the same month without touching the data rows or their schema.
# If the table does not exist yet (first ever load), no batch is loaded.
# ---------------------------------------------------------------------------
def is_batch_already_loaded(spark: SparkSession, mon_yyyy: str) -> bool:
    """Return True if a prior commit to TARGET_TABLE carries the mon_yyyy batch key."""
    if not spark.catalog.tableExists(TARGET_TABLE):
        return False

    try:
        history_df = spark.sql(f"DESCRIBE HISTORY {TARGET_TABLE}").select("userMetadata")
    except Exception as exc:
        raise BronzeIngestionError(
            f"Unable to read commit history of '{TARGET_TABLE}': {exc}"
        ) from exc

    batch_key = f"{BATCH_KEY_PREFIX}{mon_yyyy}"

    # Commit history is metadata-sized (one row per commit), so the driver-side
    # check is inexpensive and does not touch the deposit records.
    for history_row in history_df.collect():
        if history_row["userMetadata"] == batch_key:
            return True

    return False


# ---------------------------------------------------------------------------
# Step 5: Read CSV from ADLS using the explicit all-string schema
# inferSchema is disabled so no source value is type-converted at Bronze.
# Values such as '$' on Amount, NaN in Account_id/Account_number/Branch_id,
# malformed emails and masked phone numbers are preserved exactly as received.
# ---------------------------------------------------------------------------
def build_source_schema() -> StructType:
    """Return the all-string source schema defined by source_to_target_mapping."""
    return StructType([
        StructField("Customer_name", StringType(), True),
        StructField("Customer_id", StringType(), True),
        StructField("Deposit_id", StringType(), True),
        StructField("Account_id", StringType(), True),
        StructField("Account_number", StringType(), True),
        StructField("Email_address", StringType(), True),
        StructField("Branch_id", StringType(), True),
        StructField("Phone_number", StringType(), True),
        StructField("Deposit_timestamp", StringType(), True),
        StructField("Amount", StringType(), True),
    ])


def read_source_csv(spark: SparkSession, source_path: str) -> DataFrame:
    """Read deposits.csv from ADLS with the explicit source schema."""
    try:
        return spark.read \
            .option("header", "true") \
            .option("inferSchema", "false") \
            .schema(build_source_schema()) \
            .csv(source_path)
    except Exception as exc:
        raise BronzeIngestionError(
            f"Failed to read source CSV '{source_path}': {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Step 6: Add ingestion_timestamp system column
# Records when the data was loaded into the Bronze table (lineage / audit).
# This is the ONLY column added at Bronze layer.
# ---------------------------------------------------------------------------
def add_ingestion_timestamp(raw_df: DataFrame) -> DataFrame:
    """Append the ingestion_timestamp system column to the raw DataFrame."""
    return raw_df.withColumn("ingestion_timestamp", current_timestamp())


# ---------------------------------------------------------------------------
# Step 7: Append raw records into finance.deposits_raw
# Mode is "append" — every monthly load accumulates in the Bronze table.
# The batch key is recorded as Delta commit userMetadata so that a later
# re-run for the same mon_yyyy can be detected (see Step 4).
# ---------------------------------------------------------------------------
def append_to_bronze(raw_df: DataFrame, mon_yyyy: str) -> None:
    """Append the raw DataFrame to the Bronze Delta table with its batch key."""
    try:
        raw_df.write \
            .mode("append") \
            .option("userMetadata", f"{BATCH_KEY_PREFIX}{mon_yyyy}") \
            .saveAsTable(TARGET_TABLE)
    except Exception as exc:
        raise BronzeIngestionError(
            f"Failed to write records to '{TARGET_TABLE}': {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Main orchestration with error handling
# Exit code 0 on success, 1 on any failure, so the orchestrator (YAML) can
# stop the pipeline before Data Validation runs on incomplete or duplicate data.
# ---------------------------------------------------------------------------
def main() -> int:
    """Run the Bronze ingestion. Returns process exit code."""
    spark = None
    raw_df = None

    try:
        # Step 1: validate runtime parameter
        mon_yyyy = parse_mon_yyyy(sys.argv)
        logger.info("Starting Bronze ingestion for month folder '%s'", mon_yyyy)

        # Initialise SparkSession
        spark = SparkSession.builder \
            .appName("BronzeDepositsIngestion") \
            .getOrCreate()

        # Step 2: build source path and verify file presence
        source_path = build_source_path(mon_yyyy)
        logger.info("Source path: %s", source_path)
        verify_source_exists(spark, source_path)

        # Step 3: idempotency guard — refuse to load the same month twice
        if is_batch_already_loaded(spark, mon_yyyy):
            raise BronzeIngestionError(
                f"Batch '{mon_yyyy}' has already been loaded into '{TARGET_TABLE}'. "
                "Re-load aborted to prevent duplicate Bronze rows."
            )

        # Step 4: read source CSV with explicit schema
        raw_df = read_source_csv(spark, source_path)

        # Step 5: add system column
        raw_df = add_ingestion_timestamp(raw_df)

        # Step 6: cache and count once so the CSV is read a single time.
        # The cached DataFrame is reused by the write and the count is reused for logging.
        raw_df = raw_df.cache()
        records_loaded = raw_df.count()

        # A monthly full-load file with zero data rows is treated as a failure
        # so that an empty or header-only file does not silently pass through.
        if records_loaded == 0:
            raise BronzeIngestionError(
                f"Source file contains no data records: {source_path}"
            )

        # Step 7: append to Bronze table with batch key recorded in commit metadata
        append_to_bronze(raw_df, mon_yyyy)

        logger.info(
            "Bronze ingestion complete for %s. Records loaded: %d",
            mon_yyyy,
            records_loaded,
        )
        return 0

    except BronzeIngestionError as exc:
        # Known, actionable failures (bad input, missing file, duplicate batch, read/write errors)
        logger.error("Bronze ingestion failed: %s", exc)
        return 1

    except Exception:
        # Unexpected failures: log full stack trace for diagnosis
        logger.exception("Bronze ingestion failed with an unexpected error")
        return 1

    finally:
        # Release cached data and stop the session regardless of outcome
        if raw_df is not None:
            try:
                raw_df.unpersist()
            except Exception:
                logger.warning("Unable to unpersist cached DataFrame")

        if spark is not None:
            try:
                spark.stop()
            except Exception:
                logger.warning("Unable to stop SparkSession cleanly")


if __name__ == "__main__":
    sys.exit(main())
```