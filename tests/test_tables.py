import dataclasses

from app import tables
from app.tables import (
    ExtractedTable,
    _assess_table_quality,
    _validate_sql,
    diagnose_table_query,
    extract_markdown_tables,
)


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


def _sample_table(filename: str) -> ExtractedTable:
    return ExtractedTable(
        table_id="table_deadbeefcafe",
        filename=filename,
        page_number=3,
        header=["Name", "Score"],
        rows=[["Alice", "90"]],
        start_offset=0,
        end_offset=10,
        caption="Table with columns: Name, Score",
    )


def test_register_and_delete_tables_round_trip(tmp_path, monkeypatch):
    db_path = str(tmp_path / "tables.duckdb")
    patched_settings = dataclasses.replace(tables.settings, duckdb_path=db_path)
    monkeypatch.setattr(tables, "settings", patched_settings)

    tables.register_tables_for_paper("paper.pdf", [_sample_table("paper.pdf")])
    schema = tables.get_table_schemas(["paper.pdf"])
    assert "table_deadbeefcafe" in schema
    assert "page 3" in schema

    tables.delete_tables_for_paper("paper.pdf")
    schema_after_delete = tables.get_table_schemas(["paper.pdf"])
    assert schema_after_delete == ""


def test_register_tables_for_paper_replaces_stale_tables(tmp_path, monkeypatch):
    db_path = str(tmp_path / "tables.duckdb")
    patched_settings = dataclasses.replace(tables.settings, duckdb_path=db_path)
    monkeypatch.setattr(tables, "settings", patched_settings)

    tables.register_tables_for_paper("paper.pdf", [_sample_table("paper.pdf")])
    new_table = dataclasses.replace(_sample_table("paper.pdf"), table_id="table_facefeedface")
    tables.register_tables_for_paper("paper.pdf", [new_table])

    schema = tables.get_table_schemas(["paper.pdf"])
    assert "table_deadbeefcafe" not in schema
    assert "table_facefeedface" in schema


def _with_registered_table(tmp_path, monkeypatch):
    db_path = str(tmp_path / "tables.duckdb")
    patched_settings = dataclasses.replace(tables.settings, duckdb_path=db_path)
    monkeypatch.setattr(tables, "settings", patched_settings)
    tables.register_tables_for_paper("paper.pdf", [_sample_table("paper.pdf")])


def test_diagnose_table_query_no_schemas_when_nothing_ingested(tmp_path, monkeypatch):
    db_path = str(tmp_path / "does_not_exist.duckdb")
    patched_settings = dataclasses.replace(tables.settings, duckdb_path=db_path)
    monkeypatch.setattr(tables, "settings", patched_settings)

    result = diagnose_table_query("how many rows?", filenames=["paper.pdf"])
    assert result["status"] == "no_schemas"
    assert result["table_answer"] is None


def test_diagnose_table_query_not_applicable(tmp_path, monkeypatch):
    _with_registered_table(tmp_path, monkeypatch)
    monkeypatch.setattr(tables, "generate_sql_for_question", lambda q, s: "NOT_APPLICABLE")

    result = diagnose_table_query("what's the weather?", filenames=["paper.pdf"])
    assert result["status"] == "not_applicable"
    assert result["table_answer"] is None


def test_diagnose_table_query_ok_on_valid_sql(tmp_path, monkeypatch):
    _with_registered_table(tmp_path, monkeypatch)
    monkeypatch.setattr(tables, "generate_sql_for_question", lambda q, s: "SELECT * FROM table_deadbeefcafe")

    result = diagnose_table_query("show me the table", filenames=["paper.pdf"])
    assert result["status"] == "ok"
    assert result["table_answer"] is not None
    assert result["table_answer"].rows == [("Alice", 90.0)]


def test_invalid_sql_is_repaired_and_succeeds(tmp_path, monkeypatch):
    _with_registered_table(tmp_path, monkeypatch)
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


def test_invalid_sql_still_invalid_after_repair(tmp_path, monkeypatch):
    _with_registered_table(tmp_path, monkeypatch)
    monkeypatch.setattr(tables, "generate_sql_for_question", lambda q, s: "DROP TABLE table_deadbeefcafe")
    monkeypatch.setattr(tables, "repair_sql_for_question", lambda q, s, prev, reason: "DROP TABLE table_deadbeefcafe")

    result = diagnose_table_query("show me the table", filenames=["paper.pdf"])
    assert result["status"] == "invalid_sql"
    assert result["table_answer"] is None