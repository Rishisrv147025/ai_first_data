import sys
from unittest.mock import DEFAULT, MagicMock, patch

import pytest
import snowflake.connector
import snowflake.connector.errors

# Module under test. Adjust this import if the source file name differs.
import silver_deposits as sd

MODULE = "silver_deposits"

SOURCE_COLUMNS = [
    "deposit_id",
    "account_id",
    "account_number",
    "phone_number",
    "email_address",
    "branch_id",
    "deposit_timestamp",
    "ingestion_timestamp",
    "amount",
]

SILVER_COLUMNS = [
    "deposit_id",
    "account_id",
    "account_number",
    "phone_number",
    "email",
    "branch_id",
    "deposit_date",
    "amount",
]

ENV_VARS = {
    "SNOWFLAKE_URL": "acct.snowflakecomputing.com",
    "SNOWFLAKE_USER": "svc_user",
    "SNOWFLAKE_PASSWORD": "secret",
    "SNOWFLAKE_DATABASE": "FINANCE_DB",
    "SNOWFLAKE_SCHEMA": "FINANCE",
    "SNOWFLAKE_WAREHOUSE": "WH_XS",
    "SNOWFLAKE_ROLE": "LOADER_ROLE",
}

EXPECTED_SF_OPTIONS = {
    "sfURL": ENV_VARS["SNOWFLAKE_URL"],
    "sfUser": ENV_VARS["SNOWFLAKE_USER"],
    "sfPassword": ENV_VARS["SNOWFLAKE_PASSWORD"],
    "sfDatabase": ENV_VARS["SNOWFLAKE_DATABASE"],
    "sfSchema": ENV_VARS["SNOWFLAKE_SCHEMA"],
    "sfWarehouse": ENV_VARS["SNOWFLAKE_WAREHOUSE"],
    "sfRole": ENV_VARS["SNOWFLAKE_ROLE"],
}


# ---------------------------------------------------------------------------
# build_sf_options
# ---------------------------------------------------------------------------
class TestBuildSfOptions:
    def test_returns_snowflake_options_from_environment(self, monkeypatch):
        for key, value in ENV_VARS.items():
            monkeypatch.setenv(key, value)

        assert sd.build_sf_options() == EXPECTED_SF_OPTIONS

    @pytest.mark.parametrize("missing_key", list(ENV_VARS.keys()))
    def test_missing_environment_variable_raises_key_error(self, monkeypatch, missing_key):
        for key, value in ENV_VARS.items():
            monkeypatch.setenv(key, value)
        monkeypatch.delenv(missing_key)

        with pytest.raises(KeyError):
            sd.build_sf_options()


# ---------------------------------------------------------------------------
# run_cluster_ddl
# ---------------------------------------------------------------------------
@pytest.fixture
def sf_options():
    return dict(EXPECTED_SF_OPTIONS)


@pytest.fixture
def mock_connect():
    with patch("snowflake.connector.connect") as connect:
        conn = MagicMock(name="connection")
        cursor = MagicMock(name="cursor")
        conn.cursor.return_value = cursor
        connect.return_value = conn
        yield connect


class TestRunClusterDdl:
    def test_executes_statement_and_closes_resources_on_success(self, sf_options, mock_connect):
        conn = mock_connect.return_value
        cursor = conn.cursor.return_value
        ddl = sd.CLUSTER_BY_DDL

        sd.run_cluster_ddl(sf_options, ddl)

        mock_connect.assert_called_once_with(
            user="svc_user",
            password="secret",
            host="acct.snowflakecomputing.com",
            database="FINANCE_DB",
            schema="FINANCE",
            warehouse="WH_XS",
            role="LOADER_ROLE",
        )
        cursor.execute.assert_called_once_with(ddl)
        cursor.close.assert_called_once()
        conn.close.assert_called_once()

    def test_snowflake_error_during_execute_raises_runtime_error_with_cause(
        self, sf_options, mock_connect
    ):
        conn = mock_connect.return_value
        cursor = conn.cursor.return_value
        original = snowflake.connector.errors.Error("boom")
        cursor.execute.side_effect = original

        with pytest.raises(RuntimeError, match="Clustering DDL failed") as exc_info:
            sd.run_cluster_ddl(sf_options, sd.CLUSTER_BY_DDL)

        assert exc_info.value.__cause__ is original
        # Resources must still be released after a failure.
        cursor.close.assert_called_once()
        conn.close.assert_called_once()

    def test_runtime_error_message_includes_sql_statement(self, sf_options, mock_connect):
        conn = mock_connect.return_value
        conn.cursor.return_value.execute.side_effect = snowflake.connector.errors.Error("boom")
        ddl = "ALTER TABLE finance.deposits_silver CLUSTER BY (deposit_date)"

        with pytest.raises(RuntimeError) as exc_info:
            sd.run_cluster_ddl(sf_options, ddl)

        assert ddl in str(exc_info.value)

    def test_snowflake_error_on_connect_raises_runtime_error_without_closing_connection(
        self, sf_options, mock_connect
    ):
        original = snowflake.connector.errors.Error("auth failed")
        mock_connect.side_effect = original

        with pytest.raises(RuntimeError, match="Clustering DDL failed") as exc_info:
            sd.run_cluster_ddl(sf_options, sd.CLUSTER_BY_DDL)

        assert exc_info.value.__cause__ is original

    def test_non_snowflake_exception_propagates_unchanged_and_connection_is_closed(
        self, sf_options, mock_connect
    ):
        conn = mock_connect.return_value
        conn.cursor.return_value.execute.side_effect = ValueError("unexpected")

        with pytest.raises(ValueError, match="unexpected"):
            sd.run_cluster_ddl(sf_options, sd.CLUSTER_BY_DDL)

        conn.close.assert_called_once()


# ---------------------------------------------------------------------------
# main (pipeline orchestration, Spark and Snowflake fully mocked)
# ---------------------------------------------------------------------------
def _df(columns=None, count=0):
    df = MagicMock(name="DataFrame")
    df.columns = list(columns or [])
    df.count.return_value = count
    return df


class PipelineMocks:
    """Holds handles to the mocked DataFrames so tests can adjust them."""

    def __init__(self, spark, patched, validated, renamed, latest, silver, null_date_df, null_amount_df):
        self.spark = spark
        self.patched = patched
        self.validated = validated
        self.renamed = renamed
        self.latest = latest
        self.silver = silver
        self.null_date_df = null_date_df
        self.null_amount_df = null_amount_df


@pytest.fixture
def pipeline(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["silver_deposits.py", "2024-01-31 00:00:00"])

    spark = MagicMock(name="SparkSession")

    validated = MagicMock(name="validated_df")
    validated.columns = [c.upper() for c in SOURCE_COLUMNS]
    renamed = _df(SOURCE_COLUMNS)
    validated.toDF.return_value = renamed
    spark.table.return_value = validated

    latest = _df(SOURCE_COLUMNS, count=3)
    renamed.filter.return_value = latest

    t1 = _df(SOURCE_COLUMNS)
    latest.withColumn.return_value = t1
    t2 = _df(SOURCE_COLUMNS)
    t1.withColumn.return_value = t2

    silver = _df(SILVER_COLUMNS, count=3)
    t2.select.return_value = silver

    null_date_df = _df(count=0)
    null_amount_df = _df(count=0)
    silver.where.side_effect = [null_date_df, null_amount_df]

    with patch.multiple(
        MODULE,
        col=DEFAULT,
        lit=DEFAULT,
        to_timestamp=DEFAULT,
        to_date=DEFAULT,
        coalesce=DEFAULT,
        regexp_replace=DEFAULT,
        SparkSession=DEFAULT,
        build_sf_options=DEFAULT,
        run_cluster_ddl=DEFAULT,
    ) as patched:
        patched["SparkSession"].builder.appName.return_value.getOrCreate.return_value = spark
        patched["build_sf_options"].return_value = dict(EXPECTED_SF_OPTIONS)
        yield PipelineMocks(
            spark, patched, validated, renamed, latest, silver, null_date_df, null_amount_df
        )


class TestMain:
    def test_happy_path_appends_to_snowflake_and_applies_clustering(self, pipeline):
        sd.main()

        writer = pipeline.silver.write.format.return_value.options.return_value \
            .option.return_value.mode.return_value
        pipeline.silver.write.format.assert_called_once_with(sd.SNOWFLAKE_FORMAT)
        pipeline.silver.write.format.return_value.options.assert_called_once_with(
            **EXPECTED_SF_OPTIONS
        )
        pipeline.silver.write.format.return_value.options.return_value.option \
            .assert_called_once_with("dbtable", "finance.deposits_silver")
        pipeline.silver.write.format.return_value.options.return_value.option.return_value \
            .mode.assert_called_once_with("append")
        writer.save.assert_called_once()

        pipeline.patched["run_cluster_ddl"].assert_called_once_with(
            EXPECTED_SF_OPTIONS, sd.CLUSTER_BY_DDL
        )
        pipeline.spark.stop.assert_called_once()

    def test_source_table_is_read_and_columns_lowercased(self, pipeline):
        sd.main()

        pipeline.spark.table.assert_called_once_with("finance.deposits")
        pipeline.validated.toDF.assert_called_once_with(*SOURCE_COLUMNS)

    def test_batch_timestamp_is_cast_with_expected_format(self, pipeline):
        sd.main()

        pipeline.patched["lit"].assert_called_once_with("2024-01-31 00:00:00")
        pipeline.patched["to_timestamp"].assert_called_once_with(
            pipeline.patched["lit"].return_value, sd.BATCH_TS_FORMAT
        )

    def test_deposit_date_uses_both_date_patterns_via_coalesce(self, pipeline):
        sd.main()

        to_date_calls = [c.args for c in pipeline.patched["to_date"].call_args_list]
        formats = [args[1] for args in to_date_calls]
        assert formats == ["yyyy-MM-dd HH:mm:ss", "yyyy-MM-dd"]
        pipeline.patched["coalesce"].assert_called_once()

    def test_amount_is_cleaned_with_regex_before_decimal_cast(self, pipeline):
        sd.main()

        pipeline.patched["regexp_replace"].assert_called_once()
        pattern = pipeline.patched["regexp_replace"].call_args.args[1]
        assert pattern == r"[^0-9.\-]"

    def test_null_amount_rows_are_warned_but_do_not_block_append(self, pipeline):
        pipeline.null_amount_df.count.return_value = 5

        sd.main()

        pipeline.silver.write.format.assert_called_once()
        pipeline.patched["run_cluster_ddl"].assert_called_once()

    def test_missing_runtime_argument_raises_value_error(self, pipeline, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["silver_deposits.py"])

        with pytest.raises(ValueError, match="Missing runtime argument"):
            sd.main()

        pipeline.silver.write.format.assert_not_called()
        pipeline.spark.stop.assert_called_once()

    def test_empty_batch_raises_value_error_and_does_not_write(self, pipeline):
        pipeline.latest.count.return_value = 0

        with pytest.raises(ValueError, match="No rows found"):
            sd.main()

        pipeline.silver.write.format.assert_not_called()
        pipeline.patched["run_cluster_ddl"].assert_not_called()
        pipeline.spark.stop.assert_called_once()

    def test_missing_deposit_timestamp_column_raises_value_error(self, pipeline):
        pipeline.latest.columns = [c for c in SOURCE_COLUMNS if c != "deposit_timestamp"]

        with pytest.raises(ValueError, match="deposit_timestamp"):
            sd.main()

        pipeline.silver.write.format.assert_not_called()
        pipeline.spark.stop.assert_called_once()

    def test_null_deposit_date_above_threshold_blocks_append(self, pipeline):
        pipeline.null_date_df.count.return_value = 1

        with pytest.raises(ValueError, match="exceed threshold"):
            sd.main()

        pipeline.silver.write.format.assert_not_called()
        pipeline.patched["run_cluster_ddl"].assert_not_called()

    def test_null_deposit_date_at_threshold_allows_append(self, pipeline, monkeypatch):
        monkeypatch.setattr(sd, "MAX_NULL_DEPOSIT_DATE_ROWS", 2)
        pipeline.null_date_df.count.return_value = 2

        sd.main()

        pipeline.silver.write.format.assert_called_once()

    def test_schema_mismatch_blocks_append(self, pipeline):
        pipeline.silver.columns = SILVER_COLUMNS[:-1]

        with pytest.raises(ValueError, match="Silver schema mismatch"):
            sd.main()

        pipeline.silver.write.format.assert_not_called()
        pipeline.spark.stop.assert_called_once()

    def test_silver_dataframe_is_unpersisted_on_failure(self, pipeline):
        pipeline.null_date_df.count.return_value = 1

        with pytest.raises(ValueError):
            sd.main()

        pipeline.silver.unpersist.assert_called_once()
        pipeline.spark.stop.assert_called_once()

    def test_silver_dataframe_is_unpersisted_on_success(self, pipeline):
        sd.main()

        pipeline.silver.cache.assert_called_once()
        pipeline.silver.unpersist.assert_called_once()

    def test_clustering_failure_propagates_and_spark_is_stopped(self, pipeline):
        pipeline.patched["run_cluster_ddl"].side_effect = RuntimeError("Clustering DDL failed")

        with pytest.raises(RuntimeError, match="Clustering DDL failed"):
            sd.main()

        pipeline.silver.write.format.return_value.options.return_value.option \
            .return_value.mode.return_value.save.assert_called_once()
        pipeline.spark.stop.assert_called_once()