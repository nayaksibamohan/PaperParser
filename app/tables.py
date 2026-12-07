"""Structured (tabular) RAG: extracts markdown tables emitted by marker,
stores them as real typed tables in DuckDB, and answers questions about
them via text-to-SQL ("RAG over tabular data"), which the original pipeline didn't implement (tables were just flattened
into prose and left to semantic search, which is unreliable for exact
aggregates).

Concurrency note: DuckDB uses an exclusive file lock for writers. Ingestion
opens a connection, writes, and closes it immediately per paper to minimize
the time the lock is held; the query path opens short-lived read-only
connections. At real production scale (many concurrent ingestion workers +
a live query API), swap this file-backed DuckDB for a shared OLAP store
(e.g. Postgres/ClickHouse) - this module's public functions would not need
to change shape, only their implementation.
"""

import os
import re
import uuid
from dataclasses import dataclass, field

import duckdb

from app.config import settings
from app.logging_config import get_logger
from app.metrics import TABLE_QUALITY_FLAGGED
from app.openai_client import generate_sql_for_question, repair_sql_for_question

logger = get_logger(__name__)

TABLE_LINE_RE = re.compile(r"^\|\s*.*\s*\|\s*$")
_SEPARATOR_LINE_RE = re.compile(r"^\|\s*\*?\:?-{2,}\:?\*?\s*(\|\s*\*?\:?-{2,}\:?\*?\s*)*\|\s*$")
FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|CREATE|ATTACH|DETACH|COPY|PRAGMA|CALL|EXPORT|IMPORT|VACUUM"
    r"|read_csv\w*|read_parquet\w*|read_json\w*|read_text\w*|read_blob\w*|glob"
    r"|sqlite_scan|postgres_scan|postgres_attach|mysql_scan|mysql_attach|iceberg_scan|delta_scan)\b",
    re.IGNORECASE,
)


@dataclass
class ExtractedTable:
    table_id: str
    filename: str
    page_number: int
    header: list[str]
    rows: list[list[str]]
    start_offset: int
    end_offset: int
    caption: str
    # Data-quality validation: a reason string if this table's shape or
    # content looks like a low-confidence extraction (see _assess_table_quality),
    # or None if it looks like a normal data table. Never causes the table to
    # be dropped - the original marker-pdf->markdown extraction has no way to
    # get a second opinion, so flagging for review beats silently discarding
    # data that might be legitimate.
    quality_flag: str | None = field(default=None)


@dataclass
class TableAnswer:
    sql: str
    columns: list[str]
    rows: list[tuple]
    source_tables: list[str]


def _split_row(line: str) -> list[str]:
    cells = line.strip().strip("|").split("|")
    return [c.strip() for c in cells]


def _assess_table_quality(header: list[str], rows: list[list[str]]) -> str | None:
    """Data-quality validation: `extract_markdown_tables`'s header+
    separator regex will happily match things that aren't real data tables
    (e.g. a two-column key/value aside, or a markdown separator that
    coincidentally follows a one-cell line), and `_infer_column_types`
    silently falls back to VARCHAR whenever a column mixes numeric and
    non-numeric values with no signal that the mix might indicate a parsing
    issue (a footnote marker or unit suffix glued onto an otherwise-clean
    number) rather than a genuinely mixed-type column. This surfaces both
    cases for review instead of treating every regex match as equally
    trustworthy.

    Returns a short machine-readable reason string, or None if the table
    looks like a normal, unambiguous data table.
    """
    if not rows:
        return "no_data_rows"
    if len(header) < 2:
        return "single_column"

    for col_idx in range(len(header)):
        values = [row[col_idx] for row in rows if row[col_idx].strip() != ""]
        if not values:
            continue
        cleaned = [v.replace(",", "").replace("%", "") for v in values]
        parseable = sum(1 for v in cleaned if _is_float(v))
        if 0 < parseable < len(values):
            return "ambiguous_numeric_column"

    return None


def extract_markdown_tables(markdown_text: str, page_at_offset_fn, filename: str) -> tuple[str, list[ExtractedTable]]:
    """Finds GitHub-flavored markdown tables, replaces each with a short
    inline pointer (kept for semantic discoverability), and returns the
    structured tables separately for the DuckDB store.
    """
    lines = markdown_text.split("\n")
    offsets = []
    running = 0
    for line in lines:
        offsets.append(running)
        running += len(line) + 1

    tables: list[ExtractedTable] = []
    output_lines: list[str] = []
    i = 0
    while i < len(lines):
        is_header = TABLE_LINE_RE.match(lines[i]) is not None
        has_separator_next = i + 1 < len(lines) and _SEPARATOR_LINE_RE.match(lines[i + 1]) is not None
        if is_header and has_separator_next:
            header = _split_row(lines[i])
            start_offset = offsets[i]
            j = i + 2
            rows: list[list[str]] = []
            while j < len(lines) and TABLE_LINE_RE.match(lines[j]):
                row = _split_row(lines[j])
                if len(row) < len(header):
                    row = row + [""] * (len(header) - len(row))
                elif len(row) > len(header):
                    row = row[:len(header)]
                rows.append(row)
                j += 1
            end_offset = offsets[j - 1] + len(lines[j - 1])
            table_id = f"table_{uuid.uuid4().hex[:12]}"
            page_number = page_at_offset_fn(start_offset)
            caption = f"Table with columns: {', '.join(header)}"
            quality_flag = _assess_table_quality(header, rows)
            if quality_flag:
                TABLE_QUALITY_FLAGGED.labels(reason=quality_flag).inc()
                logger.warning(
                    "table_quality_flagged",
                    extra={"paper_filename": filename, "table_id": table_id, "page_number": page_number, "reason": quality_flag},
                )
            tables.append(
                ExtractedTable(
                    table_id=table_id,
                    filename=filename,
                    page_number=page_number,
                    header=header,
                    rows=rows,
                    start_offset=start_offset,
                    end_offset=end_offset,
                    caption=caption,
                    quality_flag=quality_flag,
                )
            )
            output_lines.append(
                f"[{table_id}: {caption} (page {page_number}) - full data available via structured table query]"
            )
            i = j
        else:
            output_lines.append(lines[i])
            i += 1

    flagged_count = sum(1 for t in tables if t.quality_flag)
    logger.info(
        "tables_extracted",
        extra={"paper_filename": filename, "table_count": len(tables), "flagged_count": flagged_count},
    )
    return "\n".join(output_lines), tables


def _infer_column_types(header: list[str], rows: list[list[str]]) -> list[str]:
    types = []
    for col_idx in range(len(header)):
        values = [row[col_idx] for row in rows if row[col_idx].strip() != ""]
        cleaned = [v.replace(",", "").replace("%", "") for v in values]
        if values and all(_is_float(v) for v in cleaned):
            types.append("DOUBLE")
        else:
            types.append("VARCHAR")
    return types


def _is_float(value: str) -> bool:
    try:
        float(value)
        return True
    except ValueError:
        return False


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _ensure_catalog(con) -> None:
    con.execute(
        "CREATE TABLE IF NOT EXISTS _paperparser_table_catalog ("
        "table_name VARCHAR PRIMARY KEY, filename VARCHAR, page_number INTEGER, "
        "columns VARCHAR, caption VARCHAR)"
    )


def delete_tables_for_paper(filename: str) -> None:
    """Drops every DuckDB table registered for a filename and removes its
    catalog rows. Called before re-registering a reprocessed paper and
    when a source PDF is deleted from S3 (see worker.py's handling of
    s3:ObjectRemoved events), so structured data doesn't outlive its source.
    """
    if not os.path.exists(settings.duckdb_path):
        return
    os.makedirs(os.path.dirname(settings.duckdb_path) or ".", exist_ok=True)
    con = duckdb.connect(settings.duckdb_path)
    try:
        _ensure_catalog(con)
        existing = con.execute(
            "SELECT table_name FROM _paperparser_table_catalog WHERE filename = ?", [filename]
        ).fetchall()
        for (table_name,) in existing:
            con.execute(f"DROP TABLE IF EXISTS {_quote_ident(table_name)}")
        con.execute("DELETE FROM _paperparser_table_catalog WHERE filename = ?", [filename])
        logger.info("tables_deleted_for_paper", extra={"paper_filename": filename, "table_count": len(existing)})
    finally:
        con.close()


def register_tables_for_paper(filename: str, tables: list[ExtractedTable]) -> None:
    if not tables:
        return
    delete_tables_for_paper(filename)

    os.makedirs(os.path.dirname(settings.duckdb_path) or ".", exist_ok=True)
    con = duckdb.connect(settings.duckdb_path)
    try:
        _ensure_catalog(con)
        for table in tables:
            col_types = _infer_column_types(table.header, table.rows)
            safe_cols = [f"col_{idx}" for idx in range(len(table.header))]
            col_defs = ", ".join(f"{_quote_ident(c)} {t}" for c, t in zip(safe_cols, col_types))
            con.execute(f"CREATE TABLE {_quote_ident(table.table_id)} ({col_defs})")

            placeholders = ", ".join(["?"] * len(safe_cols))
            for row in table.rows:
                values = []
                for value, col_type in zip(row, col_types):
                    if col_type == "DOUBLE":
                        cleaned = value.replace(",", "").replace("%", "")
                        values.append(float(cleaned) if cleaned.strip() != "" else None)
                    else:
                        values.append(value if value != "" else None)
                con.execute(f"INSERT INTO {_quote_ident(table.table_id)} VALUES ({placeholders})", values)

            columns_desc = ", ".join(f"{safe_cols[i]}={table.header[i]}" for i in range(len(table.header)))
            con.execute(
                "INSERT INTO _paperparser_table_catalog VALUES (?, ?, ?, ?, ?)",
                [table.table_id, filename, table.page_number, columns_desc, table.caption],
            )
        logger.info("tables_registered", extra={"paper_filename": filename, "table_count": len(tables)})
    finally:
        con.close()


def get_table_schemas(filenames: list[str] | None = None) -> str:
    if not os.path.exists(settings.duckdb_path):
        return ""
    con = duckdb.connect(settings.duckdb_path, read_only=True)
    try:
        if filenames:
            rows = con.execute(
                "SELECT table_name, filename, page_number, columns FROM _paperparser_table_catalog "
                "WHERE filename = ANY(?)",
                [filenames],
            ).fetchall()
        else:
            rows = con.execute(
                "SELECT table_name, filename, page_number, columns FROM _paperparser_table_catalog"
            ).fetchall()
    except duckdb.CatalogException:
        return ""
    finally:
        con.close()

    return "\n".join(
        f"Table {name} (from {fn}, page {page}): columns [{cols}]" for name, fn, page, cols in rows
    )


def _validate_sql(sql: str) -> bool:
    stripped = sql.strip().rstrip(";")
    if not stripped:
        return False
    if not re.match(r"^\s*(WITH|SELECT)\b", stripped, re.IGNORECASE):
        return False
    if FORBIDDEN_SQL_KEYWORDS.search(stripped):
        return False
    if ";" in stripped:
        return False
    return True


def _invalid_sql_reason(sql: str) -> str:
    stripped = sql.strip().rstrip(";")
    if not stripped:
        return "the response was empty"
    if not re.match(r"^\s*(WITH|SELECT)\b", stripped, re.IGNORECASE):
        return "the query must start with SELECT or WITH (read-only queries only)"
    if FORBIDDEN_SQL_KEYWORDS.search(stripped):
        return "the query used a forbidden keyword (only read-only SELECT is allowed)"
    if ";" in stripped:
        return "the query contained multiple statements (only a single SELECT is allowed)"
    return "the query failed validation"


def _answer_from_tables_internal(question: str, filenames: list[str] | None = None) -> tuple[str, TableAnswer | None, str | None]:
    """Core logic shared by answer_from_tables (production) and
    diagnose_table_query (eval tooling). Returns (status, table_answer, sql)
    where status distinguishes *why* no answer came back - answer_from_tables
    collapses all failure statuses to None, but the eval harness needs to
    tell "nothing ingested" apart from "SQL generator is broken" (each
    component needs its own signal, not a tautological pass/fail).

    On a validation failure, retries once with the rejection reason fed back
    into the prompt ("retry-with-repair" instead of silently discarding
    the first attempt) before giving up.
    """
    schemas = get_table_schemas(filenames)
    if not schemas:
        return "no_schemas", None, None

    sql = generate_sql_for_question(question, schemas)
    if sql.strip().upper() == "NOT_APPLICABLE":
        return "not_applicable", None, sql

    if not _validate_sql(sql):
        rejection_reason = _invalid_sql_reason(sql)
        logger.warning("rejected_generated_sql", extra={"sql": sql, "reason": rejection_reason})
        repaired_sql = repair_sql_for_question(question, schemas, sql, rejection_reason)
        if repaired_sql.strip().upper() == "NOT_APPLICABLE":
            return "not_applicable", None, repaired_sql
        if not _validate_sql(repaired_sql):
            logger.warning(
                "rejected_generated_sql_after_repair",
                extra={"sql": repaired_sql, "reason": _invalid_sql_reason(repaired_sql)},
            )
            return "invalid_sql", None, repaired_sql
        sql = repaired_sql

    con = duckdb.connect(settings.duckdb_path, read_only=True, config={"enable_external_access": False})
    try:
        cursor = con.execute(sql)
        columns = [desc for desc in cursor.description]
        try:
            rows = cursor.fetchall()
        except Exception:
            logger.exception("sql_execution_failed", extra={"sql": sql})
            return "execution_failed", None, sql
        finally:
            con.close()

        source_tables = re.findall(r"\btable_[0-9a-f]{12}\b", sql)
        return "ok", TableAnswer(sql=sql, columns=columns, rows=rows, source_tables=source_tables), sql
    except Exception:
        # Fallback catch for schema execution failures or other cursor initialization errors
        logger.exception("sql_execution_failed", extra={"sql": sql})
        return "execution_failed", None, sql


def answer_from_tables(question: str, filenames: list[str] | None = None) -> TableAnswer | None:
    _status, table_answer, _sql = _answer_from_tables_internal(question, filenames)
    return table_answer


def diagnose_table_query(question: str, filenames: list[str] | None = None) -> dict:
    """Eval-only entry point (see eval/evaluate_tables.py) that exposes why
    a table query didn't produce an answer, instead of answer_from_tables'
    single collapsed None."""
    status, table_answer, sql = _answer_from_tables_internal(question, filenames)
    return {"status": status, "table_answer": table_answer, "sql": sql}
