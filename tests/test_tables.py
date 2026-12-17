import dataclasses

import pytest

from app import tables
from app.tables import (
    NUMERIC_TYPE,
    TEXT_TYPE,
    ExtractedTable,
    _assess_table_quality,
    _execute_in_sandbox,
    _load_table_defs,
    _validate_sql,
    diagnose_table_query,
    extract_markdown_tables,
)
from tests.conftest import reset_app_db


def test_extract_markdown_tables_parses_header_and_rows():
    markdown = (
        "Some intro text.\n\n"
        "| Name | Score |\n"
        "| --- | --- |\n"
        "| Alice | 90 |\n"
        "| Bob | 85 |\n\n"
        "Some trailing text."
    )
    cleaned_text, tables = extract_markdown_tables(markdown, lambda offset: 1, "paper.pdf")

    assert len(tables) == 1
    table = tables[0]
    assert table.header == ["Name", "Score"]
    assert table.rows == [["Alice", "90"], ["Bob", "85"]]
    assert table.filename == "paper.pdf"
    assert "Alice" not in cleaned_text
    assert table.table_id in cleaned_text


def test_extract_markdown_tables_handles_no_tables():
    markdown = "Just plain prose with no tables at all,"
    cleaned_text, tables = extract_markdown_tables(markdown, lambda offset: 1, "paper.pdf")
    assert tables == []
    assert cleaned_text == markdown


def test_extract_markdown_tables_pads_short_rows():
    markdown = "| A | B | C |\n| --- | --- | --- |\n| 1 | 2 |\n"
    _, tables = extract_markdown_tables(markdown, lambda offset: 1, "paper.pdf")
    assert tables[0].rows == [["1", "2", ""]]


# --- Table data-quality validation ----------------------------------------


def test_assess_table_quality_returns_none_for_a_clean_table():
    header = ["Name", "Score"]
    rows = [["Alice", "90"], ["Bob", "85"]]
    assert _assess_table_quality(header, rows) is None


def test_assess_table_quality_flags_no_data_rows():
    assert _assess_table_quality(["A", "B"], []) == "no_data_rows"


def test_assess_table_quality_flags_single_column():
    assert _assess_table_quality(["A"], [["1"], ["2"]]) == "single_column"


def test_assess_table_quality_flags_ambiguous_numeric_column():
    # Column A mixes cleanly-numeric values with a non-numeric one (e.g. a
    # footnote marker or "N/A") - not obviously wrong, but worth a second look
    # rather than silently falling back to VARCHAR with no signal at all.
    header = ["A", "B"]
    rows = [["1", "x"], ["2", "y"], ["N/A", "z"]]
    assert _assess_table_quality(header, rows) == "ambiguous_numeric_column"


def test_assess_table_quality_does_not_flag_a_fully_non_numeric_column():
    header = ["Name", "Category"]
    rows = [["Alice", "eng"], ["Bob", "sales"]]
    assert _assess_table_quality(header, rows) is None


def test_assess_table_quality_does_not_flag_a_fully_numeric_column():
    header = ["Name", "Score"]
    rows = [["Alice", "90"], ["Bob", "85"], ["Carol", "77"]]
    assert _assess_table_quality(header, rows) is None


def test_extract_markdown_tables_still_registers_low_quality_tables():
    # A single-column "table" is flagged, not dropped - the pipeline has no
    # way to get a second opinion on marker-pdf's own extraction, so
    # flagging for review beats silently discarding data that might be
    # legitimate (e.g. a genuinely single-column list rendered as a table).
    markdown = "| A |\n| --- |\n| 1 |\n| 2 |\n"
    _, extracted = extract_markdown_tables(markdown, lambda offset: 1, "paper.pdf")
    assert len(extracted) == 1
    assert extracted[0].quality_flag == "single_column"


def test_extract_markdown_tables_leaves_clean_tables_unflagged():
    markdown = "| Name | Score |\n| --- | --- |\n| Alice | 90 |\n| Bob | 85 |\n"
    _, extracted = extract_markdown_tables(markdown, lambda offset: 1, "paper.pdf")
    assert extracted[0].quality_flag is None


def test_extract_markdown_tables_increments_quality_metric_when_flagged(monkeypatch):
    from app.metrics import TABLE_QUALITY_FLAGGED

    before = TABLE_QUALITY_FLAGGED.labels(reason="single_column")._value.get()
    markdown = "| A |\n| --- |\n| 1 |\n"
    extract_markdown_tables(markdown, lambda offset: 1, "paper.pdf")
    assert TABLE_QUALITY_FLAGGED.labels(reason="single_column")._value.get() == before + 1


def test_validate_sql_accepts_select():
    assert _validate_sql("SELECT * FROM table_abc123456789") is True


def test_validate_sql_accepts_with_cte():
    assert _validate_sql("WITH t AS (SELECT 1) SELECT * FROM t") is True


def test_validate_sql_rejects_non_select():
    assert _validate_sql("DROP TABLE foo") is False


def test_validate_sql_rejects_embedded_destructive_keyword():
    assert _validate_sql("SELECT * FROM foo; DROP TABLE foo") is False


def test_validate_sql_rejects_empty():
    assert _validate_sql(" ") is False


def test_validate_sql_rejects_multiple_statements():
    assert _validate_sql("SELECT 1; SELECT 2") is False


def test_validate_sql_rejects_postgres_admin_functions_and_settings():
    assert _validate_sql("SELECT pg_read_file('/etc/passwd')") is False
    assert _validate_sql("SELECT current_setting('server_version')") is False
    assert _validate_sql("SELECT * INTO stolen FROM table_deadbeefcafe") is False


def test_validate_sql_allows_offset_and_like_wildcards():
    assert _validate_sql("SELECT col_0 FROM table_deadbeefcafe WHERE col_0 LIKE '%a%' LIMIT 1 OFFSET 1") is True


def _sample_table(filename: str, table_id: str = "table_deadbeefcafe") -> ExtractedTable:
    return ExtractedTable(
        table_id=table_id,
        filename=filename,
        page_number=3,
        header=["Name", "Score"],
        rows=[["Alice", "90"]],
        start_offset=0,
        end_offset=10,
        caption="Table with columns: Name, Score",
    )


# --- Postgres storage (fixed schema, JSONB rows) ---------------------------


def test_register_and_delete_tables_round_trip():
    reset_app_db()
    tables.register_tables_for_paper("paper.pdf", [_sample_table("paper.pdf")])
    schema = tables.get_table_schemas(["paper.pdf"])
    assert "table_deadbeefcafe" in schema
    assert "page 3" in schema
    assert "col_0=Name (text)" in schema
    assert "col_1=Score (double precision)" in schema

    tables.delete_tables_for_paper("paper.pdf")
    schema_after_delete = tables.get_table_schemas(["paper.pdf"])
    assert schema_after_delete == ""


def test_delete_cascades_to_rows():
    from sqlalchemy import func, select

    from app.db import get_session
    from app.models import ExtractedTableRowRecord

    reset_app_db()
    tables.register_tables_for_paper("paper.pdf", [_sample_table("paper.pdf")])
    tables.delete_tables_for_paper("paper.pdf")
    with get_session() as session:
        assert session.execute(select(func.count()).select_from(ExtractedTableRowRecord)).scalar() == 0


def test_register_tables_for_paper_replaces_stale_tables():
    reset_app_db()
    tables.register_tables_for_paper("paper.pdf", [_sample_table("paper.pdf")])
    new_table = dataclasses.replace(_sample_table("paper.pdf"), table_id="table_facefeedface")
    tables.register_tables_for_paper("paper.pdf", [new_table])

    schema = tables.get_table_schemas(["paper.pdf"])
    assert "table_deadbeefcafe" not in schema
    assert "table_facefeedface" in schema


def test_register_with_no_tables_still_clears_stale_ones():
    reset_app_db()
    tables.register_tables_for_paper("paper.pdf", [_sample_table("paper.pdf")])
    tables.register_tables_for_paper("paper.pdf", [])
    assert tables.get_table_schemas(["paper.pdf"]) == ""


def test_rows_are_stored_typed_per_inferred_column_type():
    from sqlalchemy import select

    from app.db import get_session
    from app.models import ExtractedTableRecord, ExtractedTableRowRecord

    reset_app_db()
    table = ExtractedTable(
        table_id="table_0123456789ab",
        filename="paper.pdf",
        page_number=1,
        header=["Model", "F1", "Params"],
        rows=[["BERT", "88.5", "110"], ["GPT", "", "1,500"], ["T5", "90.1%", "220"]],
        start_offset=0,
        end_offset=0,
        caption="",
    )
    tables.register_tables_for_paper("paper.pdf", [table])
    with get_session() as session:
        record = session.get(ExtractedTableRecord, "table_0123456789ab")
        assert [c["type"] for c in record.columns] == [TEXT_TYPE, NUMERIC_TYPE, NUMERIC_TYPE]
        assert [c["label"] for c in record.columns] == ["Model", "F1", "Params"]
        rows = session.execute(
            select(ExtractedTableRowRecord.data).order_by(ExtractedTableRowRecord.row_index)
        ).scalars().all()
    assert rows[1] == {"col_0": "GPT", "col_1": None, "col_2": 1500.0}
    assert rows[2]["col_1"] == 90.1


def test_non_finite_values_are_treated_as_text():
    assert tables._infer_column_types(["A"], [["nan"], ["inf"]]) == [TEXT_TYPE]


def test_empty_filename_scope_means_no_tables_not_all_tables():
    reset_app_db()
    tables.register_tables_for_paper("paper.pdf", [_sample_table("paper.pdf")])
    assert tables.get_table_schemas([]) == ""
    assert tables.get_table_schemas(None) != ""


# --- Querying through the sandbox -------------------------------------------


def _with_registered_table():
    reset_app_db()
    tables.register_tables_for_paper("paper.pdf", [_sample_table("paper.pdf")])


def test_diagnose_table_query_no_schemas_when_nothing_ingested():
    reset_app_db()
    result = diagnose_table_query("how many rows?", filenames=["paper.pdf"])
    assert result["status"] == "no_schemas"
    assert result["table_answer"] is None


def test_diagnose_table_query_not_applicable(monkeypatch):
    _with_registered_table()
    monkeypatch.setattr(tables, "generate_sql_for_question", lambda q, s: "NOT_APPLICABLE")

    result = diagnose_table_query("what's the weather?", filenames=["paper.pdf"])
    assert result["status"] == "not_applicable"
    assert result["table_answer"] is None


def test_diagnose_table_query_ok_on_valid_sql(monkeypatch, sql_sandbox_role):
    _with_registered_table()
    monkeypatch.setattr(tables, "generate_sql_for_question", lambda q, s: "SELECT * FROM table_deadbeefcafe")

    result = diagnose_table_query("show me the table", filenames=["paper.pdf"])
    assert result["status"] == "ok"
    assert result["table_answer"] is not None
    assert result["table_answer"].rows == [("Alice", 90.0)]
    assert result["table_answer"].columns == ["col_0", "col_1"]
    assert result["table_answer"].source_tables == ["table_deadbeefcafe"]


def test_typed_columns_support_numeric_aggregation_and_order(monkeypatch, sql_sandbox_role):
    reset_app_db()
    table = dataclasses.replace(
        _sample_table("paper.pdf"), rows=[["Alice", "90"], ["Bob", "85"], ["Carol", "97"], ["Dan", ""]]
    )
    tables.register_tables_for_paper("paper.pdf", [table])
    monkeypatch.setattr(
        tables,
        "generate_sql_for_question",
        lambda q, s: "SELECT col_0, col_1 FROM table_deadbeefcafe WHERE col_1 IS NOT NULL ORDER BY col_1 DESC LIMIT 2;",
    )
    answer = tables.answer_from_tables("top two?", filenames=["paper.pdf"])
    assert answer.rows == [("Carol", 97.0), ("Alice", 90.0)]


def test_llm_sql_with_its_own_cte_and_like_wildcards(monkeypatch, sql_sandbox_role):
    _with_registered_table()
    monkeypatch.setattr(
        tables,
        "generate_sql_for_question",
        lambda q, s: "WITH best AS (SELECT * FROM table_deadbeefcafe WHERE col_0 LIKE 'Al%') SELECT col_1 FROM best",
    )
    answer = tables.answer_from_tables("alice's score?", filenames=["paper.pdf"])
    assert answer.rows == [(90.0,)]


def test_uppercase_table_reference_still_resolves(monkeypatch, sql_sandbox_role):
    _with_registered_table()
    monkeypatch.setattr(tables, "generate_sql_for_question", lambda q, s: "SELECT count(*) FROM TABLE_DEADBEEFCAFE")
    assert tables.answer_from_tables("how many?", filenames=["paper.pdf"]).rows == [(1,)]


def test_table_outside_callers_scope_does_not_exist_for_the_query(monkeypatch, sql_sandbox_role):
    reset_app_db()
    tables.register_tables_for_paper("mine.pdf", [_sample_table("mine.pdf")])
    tables.register_tables_for_paper("theirs.pdf", [_sample_table("theirs.pdf", table_id="table_aaaaaaaaaaaa")])
    monkeypatch.setattr(tables, "generate_sql_for_question", lambda q, s: "SELECT * FROM table_aaaaaaaaaaaa")

    result = diagnose_table_query("show me their table", filenames=["mine.pdf"])
    assert result["status"] == "execution_failed"


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM users",
        "SELECT data FROM extracted_table_rows",
        "SELECT columns FROM extracted_tables",
        "SELECT * FROM documents",
    ],
)
def test_generated_sql_cannot_read_application_tables(monkeypatch, sql_sandbox_role, sql):
    _with_registered_table()
    monkeypatch.setattr(tables, "generate_sql_for_question", lambda q, s: sql)
    result = diagnose_table_query("exfiltrate", filenames=["paper.pdf"])
    assert result["status"] == "execution_failed"


def test_sandbox_statement_timeout_stops_runaway_queries(monkeypatch, sql_sandbox_role):
    _with_registered_table()
    monkeypatch.setattr(tables, "settings", dataclasses.replace(tables.settings, table_sql_timeout_ms=200))
    with pytest.raises(Exception, match="statement timeout"):
        _execute_in_sandbox("SELECT count(*) FROM generate_series(1, 2000000000)", [])


def test_sandbox_transaction_is_read_only(sql_sandbox_role):
    with pytest.raises(Exception, match="read-only transaction"):
        _execute_in_sandbox("CREATE TEMP TABLE t (x int)", [])


def test_sandbox_caps_returned_rows(monkeypatch, sql_sandbox_role):
    monkeypatch.setattr(tables, "settings", dataclasses.replace(tables.settings, table_sql_max_rows=3))
    columns, rows = _execute_in_sandbox("SELECT g FROM generate_series(1, 10) AS g", [])
    assert columns == ["g"]
    assert len(rows) == 3


def test_query_fails_closed_when_sandbox_role_is_missing(monkeypatch):
    _with_registered_table()
    monkeypatch.setattr(
        tables, "settings", dataclasses.replace(tables.settings, table_sql_sandbox_role="no_such_role_xyz")
    )
    monkeypatch.setattr(tables, "generate_sql_for_question", lambda q, s: "SELECT * FROM table_deadbeefcafe")
    result = diagnose_table_query("show me the table", filenames=["paper.pdf"])
    assert result["status"] == "sandbox_unavailable"
    assert result["table_answer"] is None


def test_empty_table_still_has_typed_columns(monkeypatch, sql_sandbox_role):
    reset_app_db()
    tables.register_tables_for_paper("paper.pdf", [dataclasses.replace(_sample_table("paper.pdf"), rows=[])])
    defs = _load_table_defs(["paper.pdf"])
    columns, rows = _execute_in_sandbox("SELECT col_0, col_1 FROM table_deadbeefcafe", defs)
    assert columns == ["col_0", "col_1"]
    assert rows == []


def test_invalid_sql_is_repaired_and_succeeds(monkeypatch, sql_sandbox_role):
    _with_registered_table()
    calls = {"generate": 0, "repair": 0}

    def fake_generate(question, schemas):
        calls["generate"] += 1
        return "DROP TABLE table_deadbeefcafe"

    def fake_repair(question, schemas, previous_sql, rejection_reason):
        calls["repair"] += 1
        assert "SELECT or WITH" in rejection_reason
        assert previous_sql == "DROP TABLE table_deadbeefcafe"
        return "SELECT * FROM table_deadbeefcafe"

    monkeypatch.setattr(tables, "generate_sql_for_question", fake_generate)
    monkeypatch.setattr(tables, "repair_sql_for_question", fake_repair)

    result = diagnose_table_query("show me the table", filenames=["paper.pdf"])

    assert calls == {"generate": 1, "repair": 1}
    assert result["status"] == "ok"
    assert result["table_answer"].rows == [("Alice", 90.0)]


def test_invalid_sql_still_invalid_after_repair(monkeypatch):
    _with_registered_table()
    monkeypatch.setattr(tables, "generate_sql_for_question", lambda q, s: "DROP TABLE table_deadbeefcafe")
    monkeypatch.setattr(tables, "repair_sql_for_question", lambda q, s, prev, reason: "DROP TABLE table_deadbeefcafe")

    result = diagnose_table_query("show me the table", filenames=["paper.pdf"])
    assert result["status"] == "invalid_sql"
    assert result["table_answer"] is None
