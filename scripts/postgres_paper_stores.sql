-- PaperParser - Postgres schema, part 2 of 2: the paper-derived stores that
-- replaced the old DuckDB file, plus the text-to-SQL sandbox role.
--   extracted_tables / extracted_table_rows  - tables pulled out of papers (app/tables.py)
--   kg_edges                                 - knowledge graph (app/knowledge_graph.py)
--   dedup_signatures / dedup_lsh_bands       - duplicate detection (app/dedup.py)
--   index_versions                           - registry of vector-index versions
--   cleanup_outbox                           - cross-store cleanup owed after delete/supersede (app/outbox.py)
--                                              (app/index_registry.py, app/reindex.py)
--
-- Run as a Postgres superuser, after scripts/postgres_schema.sql:
--
--     psql -d paperparser -f scripts/postgres_paper_stores.sql
--
-- Also works on a database created before these tables existed, and is safe
-- to run again (IF NOT EXISTS everywhere). No data is copied from DuckDB:
-- papers ingested before this change get it back when re-uploaded.
--
-- Source of truth: app/models.py. If you change a model, mirror it here.

\set ON_ERROR_STOP on
SET client_min_messages = warning;

-- ============================================================================
-- extracted_tables / extracted_table_rows
-- Fixed schema for tables whose shape differs per paper: `columns` lists each
-- table's [{"name","label","type"}], rows hold their typed values as JSONB.
-- ============================================================================
CREATE TABLE IF NOT EXISTS extracted_tables (
    id           VARCHAR(32)   NOT NULL,
    filename     VARCHAR(1024) NOT NULL,
    page_number  INTEGER,
    caption      TEXT          NOT NULL,
    columns      JSONB         NOT NULL,
    quality_flag VARCHAR(50),
    created_at   TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    CONSTRAINT pk_extracted_tables PRIMARY KEY (id)
);

CREATE INDEX IF NOT EXISTS ix_extracted_tables_filename ON extracted_tables (filename);

CREATE TABLE IF NOT EXISTS extracted_table_rows (
    table_id  VARCHAR(32) NOT NULL,
    row_index INTEGER     NOT NULL,
    data      JSONB       NOT NULL,
    CONSTRAINT pk_extracted_table_rows PRIMARY KEY (table_id, row_index),
    CONSTRAINT fk_extracted_table_rows_table FOREIGN KEY (table_id)
        REFERENCES extracted_tables (id) ON DELETE CASCADE
);

-- ============================================================================
-- kg_edges
-- ============================================================================
CREATE TABLE IF NOT EXISTS kg_edges (
    id                 VARCHAR(36)   NOT NULL,
    filename           VARCHAR(1024) NOT NULL,
    paper_title        TEXT          NOT NULL,
    relation           VARCHAR(50)   NOT NULL,
    target_entity      TEXT          NOT NULL,
    target_entity_type VARCHAR(50),
    page_number        INTEGER,
    CONSTRAINT pk_kg_edges PRIMARY KEY (id)
);

CREATE INDEX IF NOT EXISTS ix_kg_edges_filename ON kg_edges (filename);
CREATE INDEX IF NOT EXISTS ix_kg_edges_relation ON kg_edges (relation);

-- Trigram index so query_graph's case-insensitive substring match
-- (target_entity ILIKE '%entity%') uses an index instead of a full scan.
-- A plain btree can't serve a leading-wildcard ILIKE; GIN + gin_trgm_ops can
-- (for search terms of 3+ characters). Not declared on the SQLAlchemy model:
-- create_all would fail on any database where pg_trgm isn't installed.
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE INDEX IF NOT EXISTS ix_kg_edges_target_entity_trgm
    ON kg_edges USING gin (target_entity gin_trgm_ops);

-- ============================================================================
-- dedup_signatures / dedup_lsh_bands
-- ============================================================================
CREATE TABLE IF NOT EXISTS dedup_signatures (
    filename     VARCHAR(1024) NOT NULL,
    content_hash VARCHAR(64)   NOT NULL,
    minhash      BIGINT[]      NOT NULL,
    created_at   TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    CONSTRAINT pk_dedup_signatures PRIMARY KEY (filename)
);

CREATE INDEX IF NOT EXISTS ix_dedup_signatures_content_hash ON dedup_signatures (content_hash);

CREATE TABLE IF NOT EXISTS dedup_lsh_bands (
    filename   VARCHAR(1024) NOT NULL,
    band_index SMALLINT      NOT NULL,
    band_hash  BIGINT        NOT NULL,
    CONSTRAINT pk_dedup_lsh_bands PRIMARY KEY (filename, band_index),
    CONSTRAINT fk_dedup_lsh_bands_signature FOREIGN KEY (filename)
        REFERENCES dedup_signatures (filename) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS ix_dedup_lsh_bands_band ON dedup_lsh_bands (band_index, band_hash);

-- ============================================================================
-- index_versions: one row per physical Qdrant collection (blue-green reindex).
-- The app resolves the QDRANT_COLLECTION alias to a physical collection and
-- reads that collection's row to learn which models built its vectors.
-- ============================================================================
CREATE TABLE IF NOT EXISTS index_versions (
    id                     VARCHAR(36)  NOT NULL,
    alias_name             VARCHAR(255) NOT NULL,
    collection_name        VARCHAR(255) NOT NULL,
    status                 VARCHAR(20)  NOT NULL,
    embedding_model        VARCHAR(100) NOT NULL,
    embedding_dim          INTEGER      NOT NULL,
    sparse_model           VARCHAR(200) NOT NULL,
    payload_schema_version INTEGER      NOT NULL,
    source_collection      VARCHAR(255),
    point_count            INTEGER,
    eval_passed            BOOLEAN,
    eval_summary           JSONB,
    notes                  TEXT,
    created_at             TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    built_at               TIMESTAMP WITH TIME ZONE,
    went_live_at           TIMESTAMP WITH TIME ZONE,
    retired_at             TIMESTAMP WITH TIME ZONE,
    CONSTRAINT pk_index_versions PRIMARY KEY (id),
    CONSTRAINT uq_index_versions_collection_name UNIQUE (collection_name)
);

CREATE INDEX IF NOT EXISTS ix_index_versions_alias_name ON index_versions (alias_name);
-- At most one live version per alias.
CREATE UNIQUE INDEX IF NOT EXISTS uq_index_versions_one_live_per_alias
    ON index_versions (alias_name) WHERE status = 'live';

-- ============================================================================
-- cleanup_outbox: cross-store cleanup owed after a delete/supersede (app/outbox.py).
-- Rows are inserted in the same transaction as the Document status change and
-- applied (vectors, S3 object, tables, graph edges, dedup signature) by a
-- background runner with retries.
-- ============================================================================
CREATE TABLE IF NOT EXISTS cleanup_outbox (
    id           INTEGER      GENERATED BY DEFAULT AS IDENTITY,
    action       VARCHAR(50)  NOT NULL,
    object_key   VARCHAR(1024) NOT NULL,
    reason       VARCHAR(50),
    status       VARCHAR(20)  NOT NULL DEFAULT 'pending',
    attempts     INTEGER      NOT NULL DEFAULT 0,
    last_error   TEXT,
    created_at   TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    available_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    locked_until TIMESTAMP WITH TIME ZONE,
    completed_at TIMESTAMP WITH TIME ZONE,
    CONSTRAINT pk_cleanup_outbox PRIMARY KEY (id)
);

CREATE INDEX IF NOT EXISTS ix_cleanup_outbox_object_key ON cleanup_outbox (object_key);
CREATE INDEX IF NOT EXISTS ix_cleanup_outbox_due ON cleanup_outbox (status, available_at);
-- At most one pending row per (step, paper): enqueueing twice is a no-op.
CREATE UNIQUE INDEX IF NOT EXISTS uq_cleanup_outbox_one_pending_per_step
    ON cleanup_outbox (action, object_key) WHERE status = 'pending';

-- ============================================================================
-- Text-to-SQL sandbox role. LLM-written SQL runs as this role inside a READ
-- ONLY transaction (app/tables.py). It can't log in and must NEVER be granted
-- privileges on any table. The name must match TABLE_SQL_SANDBOX_ROLE in .env.
-- ============================================================================
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'paperparser_sql_sandbox') THEN
    CREATE ROLE paperparser_sql_sandbox NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT;
  END IF;
END $$;
GRANT paperparser_sql_sandbox TO paperparser_app;

-- ============================================================================
-- Hand every table, sequence and the public schema to the application role,
-- so the app (which connects as paperparser_app) can use what the superuser
-- just created.
-- ============================================================================
DO $$ DECLARE r record; BEGIN
  FOR r IN SELECT tablename FROM pg_tables WHERE schemaname = 'public' LOOP
    EXECUTE format('ALTER TABLE public.%I OWNER TO paperparser_app', r.tablename);
  END LOOP;
  FOR r IN SELECT sequence_name FROM information_schema.sequences WHERE sequence_schema = 'public' LOOP
    EXECUTE format('ALTER SEQUENCE public.%I OWNER TO paperparser_app', r.sequence_name);
  END LOOP;
END $$;
ALTER SCHEMA public OWNER TO paperparser_app;
