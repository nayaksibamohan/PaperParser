"""Structured (tabular) RAG: extracts markdown tables emitted by marker,
stores them in Postgres, and answers questions about them via text-to-SQL
("RAG over tabular data") - semantic search over flattened table text is
unreliable for exact lookups, comparisons and aggregates.

Storage - fixed schema, dynamic tables
--------------------------------------
Every paper's tables have a different shape, so nothing here issues DDL per
table. Each extracted table is one `extracted_tables` row (its column names
and inferred types in a JSONB `columns` list) plus one `extracted_table_rows`
row per data row (values as JSONB, already typed). The schema is static,
owned by app/models.py, and deleting a table cascades to its rows.

Querying - typed CTEs inside a sandbox
--------------------------------------
The LLM is shown each table as if it were a real typed table
(`table_ab12cd34ef56(col_0 text, col_1 double precision)`) and writes plain
SQL against it. Before execution, every in-scope table the SQL references is
materialized as a CTE whose rows are inlined as literal VALUES:

    WITH "table_ab12cd34ef56" AS (
        SELECT v.c0::text AS "col_0", v.c1::double precision AS "col_1"
        FROM (VALUES ('BERT', 88.5), ...) AS v(c0, c1)
    )
    <the LLM's SQL>

and the whole statement runs in a READ ONLY transaction, under a
statement_timeout, as a dedicated role with no privileges on any table
(settings.table_sql_sandbox_role). Inlining the rows (rather than having the
CTE select from extracted_table_rows) is what makes the sandbox airtight:
the role needs no read access at all, so model-written SQL physically cannot
reach other users' tables, other document groups' tables, or any
application table (users, sessions, ...) - access control is enforced by the
database, not by inspecting the SQL. Tables outside the caller's scope are
simply never defined, so referencing one fails as "relation does not exist".
"""

import math
import re
import uuid
from dataclasses import dataclass, field

from psycopg2 import sql as pg_sql
from sqlalchemy import delete, insert, select

from app.config import settings
from app.db import _get_engine, get_session
from app import telemetry
from app.logging_config import get_logger
from app.metrics import TABLE_QUALITY_FLAGGED
from app.models import ExtractedTableRecord, ExtractedTableRowRecord
from app.openai_client import generate_sql_for_question, repair_sql_for_question

logger = get_logger(__name__)

TABLE_LINE_RE = re.compile(r"^\|\s*.*\s*\|\s*$")
_SEPARATOR_LINE_RE = re.compile(r"^\|\s*\*?\:?-{2,}\:?\*?\s*(\|\s*\*?\:?-{2,}\:?\*?\s*)*\|\s*$")
# Defense in depth only - the real boundary is the privilege-less sandbox role
# + READ ONLY transaction (see module docstring). Rejecting these up front
# gives the model a clear repair hint instead of an opaque permission error.
FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b(DROP|DELETE|INSERT|UPDATE|MERGE|ALTER|CREATE|TRUNCATE|GRANT|REVOKE|COPY|CALL|DO|EXECUTE|PREPARE"
    r"|VACUUM|ANALYZE|CLUSTER|REINDEX|LOCK|LISTEN|NOTIFY|UNLISTEN|SET|RESET|INTO|LOAD|COMMENT|SECURITY"
    r"|pg_\w+|lo_\w+|dblink\w*|current_setting|set_config|txid_\w+)\b",
    re.IGNORECASE,
)
TABLE_ID_RE = re.compile(r"\btable_[0-9a-f]{12}\b", re.IGNORECASE)
_WITH_PREFIX_RE = re.compile(r"^\s*WITH\s+(RECURSIVE\s+)?", re.IGNORECASE)

TEXT_TYPE = "text"
NUMERIC_TYPE = "double precision"
_ALLOWED_TYPES = {TEXT_TYPE, NUMERIC_TYPE}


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
    silently falls back to text whenever a column mixes numeric and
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
    structured tables separately for the Postgres table store.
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
            types.append(NUMERIC_TYPE)
        else:
            types.append(TEXT_TYPE)
    return types


def _is_float(value: str) -> bool:
    # Finite only: "nan"/"inf" parse as floats in Python but can't be stored
    # in JSONB and are never meant as numbers in a paper's table.
    try:
        return math.isfinite(float(value))
    except ValueError:
        return False


def _coerce_value(value: str, col_type: str):
    if col_type == NUMERIC_TYPE:
        cleaned = value.replace(",", "").replace("%", "")
        return float(cleaned) if cleaned.strip() != "" else None
    return value if value != "" else None


def _column_name(index: int) -> str:
    return f"col_{index}"


def delete_tables_for_paper(filename: str) -> None:
    """Removes every extracted table (and, via ON DELETE CASCADE, every row)
    registered for a filename. Called before re-registering a reprocessed
    paper, when a source PDF is deleted from S3, and when a paper is
    superseded by a newer version, so structured data never outlives its
    source."""
    with get_session() as session:
        result = session.execute(delete(ExtractedTableRecord).where(ExtractedTableRecord.filename == filename))
        deleted = result.rowcount or 0
    logger.info("tables_deleted_for_paper", extra={"paper_filename": filename, "table_count": deleted})


def register_tables_for_paper(filename: str, tables: list[ExtractedTable]) -> None:
    """Replaces this filename's tables wholesale in ONE transaction - a
    reprocess either fully swaps the old tables for the new ones or leaves
    the old ones untouched, never a half-written mix. Always clears stale
    tables first, even when the new extraction found none."""
    with get_session() as session:
        session.execute(delete(ExtractedTableRecord).where(ExtractedTableRecord.filename == filename))
        row_records: list[dict] = []
        for table in tables:
            col_types = _infer_column_types(table.header, table.rows)
            columns = [
                {"name": _column_name(idx), "label": label, "type": col_type}
                for idx, (label, col_type) in enumerate(zip(table.header, col_types))
            ]
            session.add(
                ExtractedTableRecord(
                    id=table.table_id,
                    filename=filename,
                    page_number=table.page_number,
                    caption=table.caption,
                    columns=columns,
                    quality_flag=table.quality_flag,
                )
            )
            for row_index, row in enumerate(table.rows):
                data = {
                    _column_name(idx): _coerce_value(value, col_type)
                    for idx, (value, col_type) in enumerate(zip(row, col_types))
                }
                row_records.append({"table_id": table.table_id, "row_index": row_index, "data": data})
        session.flush()
        if row_records:
            session.execute(insert(ExtractedTableRowRecord), row_records)
    logger.info("tables_registered", extra={"paper_filename": filename, "table_count": len(tables)})


@dataclass
class _TableDef:
    table_id: str
    filename: str
    page_number: int | None
    columns: list[dict]


def _load_table_defs(filenames: list[str] | None, table_ids: set[str] | None = None) -> list[_TableDef]:
    """filenames=None means "no filename filter" (internal/eval use); an
    EMPTY list means the caller's resolved scope is empty and must yield
    nothing - never "everything" (ACCESS_CONTROL_DESIGN.md sec.4)."""
    if filenames is not None and len(filenames) == 0:
        return []
    stmt = select(ExtractedTableRecord).order_by(ExtractedTableRecord.filename, ExtractedTableRecord.id)
    if filenames is not None:
        stmt = stmt.where(ExtractedTableRecord.filename.in_(filenames))
    if table_ids is not None:
        if not table_ids:
            return []
        stmt = stmt.where(ExtractedTableRecord.id.in_(table_ids))
    with get_session() as session:
        records = session.execute(stmt).scalars().all()
        return [
            _TableDef(table_id=r.id, filename=r.filename, page_number=r.page_number, columns=list(r.columns))
            for r in records
        ]


def _column_type(column: dict) -> str:
    col_type = column.get("type")
    return col_type if col_type in _ALLOWED_TYPES else TEXT_TYPE


def get_table_schemas(filenames: list[str] | None = None) -> str:
    defs = _load_table_defs(filenames)
    return "\n".join(
        f"Table {d.table_id} (from {d.filename}, page {d.page_number}): columns ["
        + ", ".join(f"{c['name']}={c.get('label', '')} ({_column_type(c)})" for c in d.columns)
        + "]"
        for d in defs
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
        return "the query used a forbidden keyword or function (only read-only SELECT over the listed tables is allowed)"
    if ";" in stripped:
        return "the query contained multiple statements (only a single SELECT is allowed)"
    return "the query failed validation"


def _load_rows(table_ids: list[str]) -> dict[str, list[dict]]:
    rows_by_table: dict[str, list[dict]] = {table_id: [] for table_id in table_ids}
    if not table_ids:
        return rows_by_table
    stmt = (
        select(ExtractedTableRowRecord.table_id, ExtractedTableRowRecord.data)
        .where(ExtractedTableRowRecord.table_id.in_(table_ids))
        .order_by(ExtractedTableRowRecord.table_id, ExtractedTableRowRecord.row_index)
    )
    with get_session() as session:
        for table_id, data in session.execute(stmt):
            rows_by_table[table_id].append(data)
    return rows_by_table


def _cte_template(table_def: _TableDef, rows: list[dict]) -> tuple[pg_sql.Composed, list]:
    """One CTE exposing a stored table as `table_<id>(col_0 <type>, ...)`.
    Values are bound parameters (rendered client-side by psycopg2), column
    names and types come only from our own fixed vocabulary - nothing from
    the paper is ever spliced into the SQL text unescaped."""
    columns = table_def.columns
    name = pg_sql.Identifier(table_def.table_id.lower())
    if not columns:
        return pg_sql.SQL("{} AS (SELECT WHERE false)").format(name), []

    typed = [(pg_sql.Identifier(c["name"]), pg_sql.SQL(_column_type(c))) for c in columns]
    if not rows:
        select_list = pg_sql.SQL(", ").join(
            pg_sql.SQL("NULL::{} AS {}").format(col_type, col_name) for col_name, col_type in typed
        )
        return pg_sql.SQL("{} AS (SELECT {} WHERE false)").format(name, select_list), []

    select_list = pg_sql.SQL(", ").join(
        pg_sql.SQL("v.{}::{} AS {}").format(pg_sql.Identifier(f"c{i}"), col_type, col_name)
        for i, (col_name, col_type) in enumerate(typed)
    )
    row_placeholder = pg_sql.SQL("({})").format(pg_sql.SQL(", ").join(pg_sql.Placeholder() for _ in columns))
    values = pg_sql.SQL(", ").join(row_placeholder for _ in rows)
    aliases = pg_sql.SQL(", ").join(pg_sql.Identifier(f"c{i}") for i in range(len(columns)))
    params: list = []
    for row in rows:
        params.extend(row.get(c["name"]) for c in columns)
    template = pg_sql.SQL("{} AS (SELECT {} FROM (VALUES {}) AS v({}))").format(name, select_list, values, aliases)
    return template, params


def _with_table_ctes(cursor, llm_sql: str, table_defs: list[_TableDef], rows_by_table: dict[str, list[dict]]) -> str:
    """Returns the final statement text: our CTEs prepended to the model's
    SQL. If the model wrote its own WITH clause, ours are merged into it
    (WITH ours, theirs ...) rather than wrapping the query in a subquery,
    so its ORDER BY/LIMIT semantics are untouched."""
    if not table_defs:
        return llm_sql
    rendered = []
    for table_def in table_defs:
        template, params = _cte_template(table_def, rows_by_table.get(table_def.table_id, []))
        rendered.append(cursor.mogrify(template, params).decode("utf-8"))
    ctes = ",\n".join(rendered)

    match = _WITH_PREFIX_RE.match(llm_sql)
    if match:
        recursive = "RECURSIVE " if match.group(1) else ""
        return f"WITH {recursive}{ctes},\n{llm_sql[match.end():]}"
    return f"WITH {ctes}\n{llm_sql}"


class SandboxUnavailable(RuntimeError):
    pass


def _execute_in_sandbox(llm_sql: str, table_defs: list[_TableDef]) -> tuple[list[str], list[tuple]]:
    rows_by_table = _load_rows([d.table_id for d in table_defs])
    raw = _get_engine(settings.app_db_url).raw_connection()
    try:
        cursor = raw.cursor()
        # Must be the transaction's first statement.
        cursor.execute("SET TRANSACTION READ ONLY")
        cursor.execute("SELECT set_config('statement_timeout', %s, true)", (str(settings.table_sql_timeout_ms),))
        try:
            cursor.execute(pg_sql.SQL("SET LOCAL ROLE {}").format(pg_sql.Identifier(settings.table_sql_sandbox_role)))
        except Exception as exc:
            raise SandboxUnavailable(str(exc)) from exc
        statement = _with_table_ctes(cursor, llm_sql, table_defs, rows_by_table)
        # No params on purpose: the model's SQL may contain literal '%'.
        cursor.execute(statement)
        columns = [desc.name for desc in cursor.description] if cursor.description else []
        rows = [tuple(row) for row in cursor.fetchmany(settings.table_sql_max_rows)]
        return columns, rows
    finally:
        try:
            raw.rollback()  # ends the READ ONLY tx and drops the SET LOCAL ROLE
        finally:
            raw.close()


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

    sql = sql.strip().rstrip(";").strip()
    referenced_ids = {match.lower() for match in TABLE_ID_RE.findall(sql)}
    # Only tables that are BOTH referenced and inside the caller's scope get
    # defined; anything else the SQL names doesn't exist for this query.
    table_defs = _load_table_defs(filenames, table_ids=referenced_ids)

    try:
        columns, rows = _execute_in_sandbox(sql, table_defs)
    except SandboxUnavailable:
        logger.error(
            "sql_sandbox_role_unavailable",
            extra={"role": settings.table_sql_sandbox_role},
            exc_info=True,
        )
        return "sandbox_unavailable", None, sql
    except Exception:
        logger.exception("sql_execution_failed", extra={"sql": sql})
        return "execution_failed", None, sql

    source_tables = sorted(d.table_id for d in table_defs)
    return "ok", TableAnswer(sql=sql, columns=columns, rows=rows, source_tables=source_tables), sql


@telemetry.traced("tables.answer_from_tables")
def answer_from_tables(question: str, filenames: list[str] | None = None) -> TableAnswer | None:
    _status, table_answer, _sql = _answer_from_tables_internal(question, filenames)
    return table_answer


def diagnose_table_query(question: str, filenames: list[str] | None = None) -> dict:
    """Eval-only entry point (see eval/evaluate_tables.py) that exposes why
    a table query didn't produce an answer, instead of answer_from_tables'
    single collapsed None."""
    status, table_answer, sql = _answer_from_tables_internal(question, filenames)
    return {"status": status, "table_answer": table_answer, "sql": sql}


def sandbox_role_setup_statements(role: str, app_role: str) -> list[str]:
    """DDL that creates the privilege-less text-to-SQL role and lets the
    application role switch to it (SET ROLE). Needs CREATEROLE (or a
    superuser). Mirrors the sandbox-role section of
    scripts/postgres_paper_stores.sql; used by the
    test suite to provision the role in a test database."""
    role_ident = '"' + role.replace('"', '""') + '"'
    app_ident = '"' + app_role.replace('"', '""') + '"'
    role_literal = "'" + role.replace("'", "''") + "'"
    return [
        "DO $$ BEGIN "
        f"IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = {role_literal}) THEN "
        f"CREATE ROLE {role_ident} NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT; "
        "END IF; END $$",
        f"GRANT {role_ident} TO {app_ident}",
    ]


def sandbox_role_ready(connection, role: str) -> bool:
    """True when `role` exists and the connected user may SET ROLE to it."""
    row = connection.exec_driver_sql(
        "SELECT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = %(r)s) "
        "AND pg_has_role(current_user, (SELECT oid FROM pg_roles WHERE rolname = %(r)s), 'MEMBER')",
        {"r": role},
    ).scalar()
    return bool(row)
