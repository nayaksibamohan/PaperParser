-- PostgreSQL DDL for PaperParser's persistence layer (app/db.py, app/models.py).
--
-- Run this once against a freshly created Postgres database, before the
-- app ever connects - app/db.py's init_db() only ever does
-- Base.metadata.create_all(), which is a no-op safety net for tables that
-- already exist, not a substitute for this file. There is no Alembic (or
-- any other migration framework) in this project; scripts/migrate_*.py
-- handle adding columns to an *existing, populated* deployment later -
-- irrelevant for a brand-new database, which gets the current schema
-- directly from this file.
--
-- Source of truth: app/models.py. If you change a model, mirror the change
-- here by hand.
--
-- Usage (psql, connected as the application role this database belongs
-- to - see POSTGRES_USER in .env.example):
--
--     psql "postgresql://paperparser_app:<password>@localhost:5432/paperparser" -f scripts/postgres_schema.sql
--
-- If that role/database doesn't exist yet, connect as a superuser (e.g.
-- the default `postgres` role) and create them first:
--
--     CREATE USER paperparser_app WITH PASSWORD 'changeme';
--     CREATE DATABASE paperparser OWNER paperparser_app;
--
-- No views or other object types are needed - the current schema is
-- tables (+ their indexes/constraints) only.
--
-- ============================================================================
-- users
-- ============================================================================
CREATE TABLE users (
    id            VARCHAR(36) NOT NULL,
    email         VARCHAR(255) NOT NULL,
    password_hash VARCHAR(100) NOT NULL,
    role          VARCHAR(20) DEFAULT 'user' NOT NULL,
    is_active     BOOLEAN     DEFAULT TRUE NOT NULL,
    created_at    TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    created_by    VARCHAR(36),
    CONSTRAINT pk_users PRIMARY KEY (id),
    CONSTRAINT uq_users_email UNIQUE (email),
    CONSTRAINT fk_users_created_by FOREIGN KEY (created_by) REFERENCES users (id)
);

-- ============================================================================
-- user_groups
-- ============================================================================
CREATE TABLE user_groups (
    id             VARCHAR(36) NOT NULL,
    name           VARCHAR(255) NOT NULL,
    description    TEXT,
    owner_id       VARCHAR(36) NOT NULL,
    created_by     VARCHAR(36),
    created_at     TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    updated_by     VARCHAR(36),
    updated_at     TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    is_deactivated BOOLEAN     DEFAULT FALSE NOT NULL,
    deactivated_by VARCHAR(36),
    deactivated_at TIMESTAMP WITH TIME ZONE,
    CONSTRAINT pk_user_groups PRIMARY KEY (id),
    CONSTRAINT fk_user_groups_owner FOREIGN KEY (owner_id) REFERENCES users (id),
    CONSTRAINT fk_user_groups_created_by FOREIGN KEY (created_by) REFERENCES users (id),
    CONSTRAINT fk_user_groups_updated_by FOREIGN KEY (updated_by) REFERENCES users (id),
    CONSTRAINT fk_user_groups_deactivated_by FOREIGN KEY (deactivated_by) REFERENCES users (id)
);

CREATE INDEX idx_user_groups_owner_id ON user_groups (owner_id);

-- ============================================================================
-- group_memberships
-- ============================================================================
CREATE TABLE group_memberships (
    id             VARCHAR(36) NOT NULL,
    user_id        VARCHAR(36) NOT NULL,
    user_group_id  VARCHAR(36) NOT NULL,
    created_by     VARCHAR(36),
    created_at     TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    is_deactivated BOOLEAN     DEFAULT FALSE NOT NULL,
    deactivated_by VARCHAR(36),
    deactivated_at TIMESTAMP WITH TIME ZONE,
    CONSTRAINT pk_group_memberships PRIMARY KEY (id),
    -- No FK on user_id: members can be service principals ("service:<hash>"),
    -- which have no users row (ACCESS_CONTROL_DESIGN.md sec.5).
    CONSTRAINT fk_group_memberships_group FOREIGN KEY (user_group_id) REFERENCES user_groups (id),
    CONSTRAINT fk_group_memberships_created_by FOREIGN KEY (created_by) REFERENCES users (id),
    CONSTRAINT fk_group_memberships_deactivated_by FOREIGN KEY (deactivated_by) REFERENCES users (id)
);

CREATE INDEX idx_group_memberships_user_id ON group_memberships (user_id);
CREATE INDEX idx_group_memberships_group_id ON group_memberships (user_group_id);

-- ============================================================================
-- onboarding_requests
-- ============================================================================
CREATE TABLE onboarding_requests (
    id                  VARCHAR(36) NOT NULL,
    requested_by        VARCHAR(36) NOT NULL,
    target_email        VARCHAR(255) NOT NULL,
    target_user_group_id VARCHAR(36) NOT NULL,
    status              VARCHAR(20) DEFAULT 'PENDING' NOT NULL,
    reviewed_by         VARCHAR(36),
    reviewed_at         TIMESTAMP WITH TIME ZONE,
    decision_notes      TEXT,
    created_at          TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    CONSTRAINT pk_onboarding_requests PRIMARY KEY (id),
    CONSTRAINT fk_onboarding_requests_by FOREIGN KEY (requested_by) REFERENCES users (id),
    CONSTRAINT fk_onboarding_requests_target_group FOREIGN KEY (target_user_group_id) REFERENCES user_groups (id),
    CONSTRAINT fk_onboarding_requests_reviewed_by FOREIGN KEY (reviewed_by) REFERENCES users (id)
);

CREATE INDEX idx_onboarding_requests_by ON onboarding_requests (requested_by);
CREATE INDEX idx_onboarding_requests_status ON onboarding_requests (status);

-- ============================================================================
-- document_groups
-- ============================================================================
CREATE TABLE document_groups (
    id             VARCHAR(36) NOT NULL,
    name           VARCHAR(255) NOT NULL,
    description    TEXT,
    metadata_json  JSON,
    owner_id       VARCHAR(36),
    content_version INTEGER    DEFAULT 0 NOT NULL,
    created_by     VARCHAR(36),
    created_at     TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    updated_by     VARCHAR(36),
    updated_at     TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    is_deactivated BOOLEAN     DEFAULT FALSE NOT NULL,
    deactivated_by VARCHAR(36),
    deactivated_at TIMESTAMP WITH TIME ZONE,
    CONSTRAINT pk_document_groups PRIMARY KEY (id),
    CONSTRAINT uq_document_groups_name UNIQUE (name),
    -- Nullable: The system-created "Default" group (app/models.py's
    -- DocumentGroup docstring) has no single human owner and stays
    -- admin-managed-only. Every other row gets owner_id = its creator.
    CONSTRAINT fk_document_groups_owner FOREIGN KEY (owner_id) REFERENCES users (id),
    CONSTRAINT fk_document_groups_created_by FOREIGN KEY (created_by) REFERENCES users (id),
    CONSTRAINT fk_document_groups_updated_by FOREIGN KEY (updated_by) REFERENCES users (id),
    CONSTRAINT fk_document_groups_deactivated_by FOREIGN KEY (deactivated_by) REFERENCES users (id)
);

CREATE INDEX idx_document_groups_owner_id ON document_groups (owner_id);

-- ============================================================================
-- document_group_user_group_associations
-- ============================================================================
CREATE TABLE document_group_user_group_associations (
    id                VARCHAR(36) NOT NULL,
    document_group_id VARCHAR(36) NOT NULL,
    user_group_id     VARCHAR(36) NOT NULL,
    created_by        VARCHAR(36),
    created_at        TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    is_deactivated    BOOLEAN     DEFAULT FALSE NOT NULL,
    deactivated_by    VARCHAR(36),
    deactivated_at    TIMESTAMP WITH TIME ZONE,
    CONSTRAINT pk_dg_ug_assoc PRIMARY KEY (id),
    CONSTRAINT fk_dg_ug_assoc_doc_group FOREIGN KEY (document_group_id) REFERENCES document_groups (id),
    CONSTRAINT fk_dg_ug_assoc_user_group FOREIGN KEY (user_group_id) REFERENCES user_groups (id),
    CONSTRAINT fk_dg_ug_assoc_created_by FOREIGN KEY (created_by) REFERENCES users (id),
    CONSTRAINT fk_dg_ug_assoc_deactivated_by FOREIGN KEY (deactivated_by) REFERENCES users (id)
);

CREATE INDEX idx_dg_ug_assoc_doc_group ON document_group_user_group_associations (document_group_id);
CREATE INDEX idx_dg_ug_assoc_user_group ON document_group_user_group_associations (user_group_id);

-- ============================================================================
-- documents
-- ============================================================================
CREATE TABLE documents (
    id                     VARCHAR(36) NOT NULL,
    object_key             VARCHAR(1024) NOT NULL,
    original_filename      VARCHAR(500) NOT NULL,
    owner_user_id          VARCHAR(36),
    document_group_id      VARCHAR(36) NOT NULL,
    status                 VARCHAR(20) DEFAULT 'uploaded' NOT NULL,
    status_detail          TEXT,
    superseded_by_document_id VARCHAR(36),
    created_at             TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    updated_at             TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    CONSTRAINT pk_documents PRIMARY KEY (id),
    CONSTRAINT uq_documents_object_key UNIQUE (object_key),
    -- No FK on owner_user_id: service/anonymous principals can upload too.
    CONSTRAINT fk_documents_group FOREIGN KEY (document_group_id) REFERENCES document_groups (id),
    CONSTRAINT fk_documents_superseded_by FOREIGN KEY (superseded_by_document_id) REFERENCES documents (id)
);

CREATE INDEX idx_documents_group_id ON documents (document_group_id);

-- ============================================================================
-- document_events
-- ============================================================================
CREATE TABLE document_events (
    id          INTEGER     GENERATED BY DEFAULT AS IDENTITY,
    document_id VARCHAR(36) NOT NULL,
    stage       VARCHAR(50) NOT NULL,
    message     TEXT,
    created_at  TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    CONSTRAINT pk_document_events PRIMARY KEY (id),
    CONSTRAINT fk_document_events_document FOREIGN KEY (document_id) REFERENCES documents (id)
);

CREATE INDEX idx_document_events_doc_id ON document_events (document_id);

-- ============================================================================
-- query_sessions
-- ============================================================================
CREATE TABLE query_sessions (
    id            VARCHAR(36) NOT NULL,
    owner_user_id VARCHAR(36) NOT NULL,
    title         VARCHAR(500),
    created_at    TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    updated_at    TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    -- No FK on owner_user_id: service/anonymous principals can own sessions too.
    CONSTRAINT pk_query_sessions PRIMARY KEY (id)
);

CREATE INDEX idx_query_sessions_owner ON query_sessions (owner_user_id);

-- ============================================================================
-- query_messages
-- ============================================================================
CREATE TABLE query_messages (
    id                VARCHAR(36) NOT NULL,
    session_id        VARCHAR(36) NOT NULL,
    role              VARCHAR(20) NOT NULL,
    content           TEXT        NOT NULL,
    trace_id          VARCHAR(64),
    user_group_id     VARCHAR(36),
    document_group_id VARCHAR(36),
    citations         JSON,
    faithfulness      VARCHAR(20),
    reasoning         TEXT,
    created_at        TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    CONSTRAINT pk_query_messages PRIMARY KEY (id),
    CONSTRAINT fk_query_messages_session FOREIGN KEY (session_id) REFERENCES query_sessions (id),
    CONSTRAINT fk_query_messages_user_group FOREIGN KEY (user_group_id) REFERENCES user_groups (id),
    CONSTRAINT fk_query_messages_doc_group FOREIGN KEY (document_group_id) REFERENCES document_groups (id)
);

CREATE INDEX idx_query_messages_session_id ON query_messages (session_id);
CREATE INDEX idx_query_messages_trace_id ON query_messages (trace_id);

-- ============================================================================
-- call_costs
-- ============================================================================
CREATE TABLE call_costs (
    id                INTEGER     GENERATED BY DEFAULT AS IDENTITY,
    trace_id          VARCHAR(64) NOT NULL,
    session_id        VARCHAR(36),
    call_type         VARCHAR(50) NOT NULL,
    model             VARCHAR(100) NOT NULL,
    prompt_tokens     INTEGER     DEFAULT 0 NOT NULL,
    completion_tokens INTEGER     DEFAULT 0 NOT NULL,
    cost_usd          DOUBLE PRECISION DEFAULT 0 NOT NULL,
    created_at        TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP NOT NULL,
    CONSTRAINT pk_call_costs PRIMARY KEY (id),
    CONSTRAINT fk_call_costs_session FOREIGN KEY (session_id) REFERENCES query_sessions (id)
);

CREATE INDEX idx_call_costs_trace_id ON call_costs (trace_id);
CREATE INDEX idx_call_costs_session_id ON call_costs (session_id);
