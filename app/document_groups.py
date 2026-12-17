"""Document Group CRUD, User-Group grants, and the query/upload
access-control chain from ACCESS_CONTROL_DESIGN.md sec.4-5. This is the
module every retrieval-serving endpoint in api.py runs through before it
touches the cache, Qdrant, or the Postgres table/graph stores - see resolve_query_scope, which is the
single choke point for "is this caller even allowed to see these
documents".

Exceptions are typed narrowly so api.py can map them to the right HTTP
status without re-derivng which case occurred: LookupError for "that group
doesn't exist", GroupAccessDenied for "it exists but you can't use it",
ValueError for a request-shape problem (e.g. a requested filename outside
the resolved scope).
"""

from dataclasses import dataclass
from datetime import datetime, timezone

from app.auth import ANONYMOUS_PRINCIPAL, Principal
from app.db import get_session
from app.models import Document, DocumentGroup, DocumentGroupUserGroupAssociation, GroupMembership

DEFAULT_DOCUMENT_GROUP_NAME = "Default"


class GroupAccessDenied(Exception):
    pass


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def get_or_create_default_document_group(created_by: str | None = None) -> DocumentGroup:
    """The permanent home for documents with no explicit Document Group -
    both the one-time migration cutover (scripts/migrate_access_control.py,
    which backfills every pre-existing Document row into it) and the
    ongoing direct-s3-drop ingestion fallback (app.doc_status's
    get-or-create path) land here, so document_group_id never needs a
    null/"ungrouped" state anywhere in the authorization logic
    (ACCESS_CONTROL_DESIGN.md sec.4). Idempotent by name (DocumentGroup.name
    is globally unique) rather than a fixed id, since ids are only assigned
    at insert time.
    """
    with get_session() as session:
        group = session.query(DocumentGroup).filter(DocumentGroup.name == DEFAULT_DOCUMENT_GROUP_NAME).one_or_none()
        if group is not None:
            session.expunge(group)
            return group
        group = DocumentGroup(
            name=DEFAULT_DOCUMENT_GROUP_NAME,
            description="Default group for documents with no explicit assignment (migration cutover, direct S3 drops).",
            created_by=created_by,
        )
        session.add(group)
        try:
            session.flush()
        except Exception:
            # Lost a creation race to another caller - fetch the winner's row.
            session.rollback()
            group = session.query(DocumentGroup).filter(DocumentGroup.name == DEFAULT_DOCUMENT_GROUP_NAME).one().one()
        session.expunge(group)
        return group


def create_document_group(
    name: str,
    description: str | None,
    metadata: dict | None,
    created_by: str | None,
    owner_id: str | None = None,
) -> DocumentGroup:
    """Any real authenticated user may create a Document Group and becomes
    its owner - the router passes the caller's own principal id as both
    owner_id and created_by, the same pattern
    app.user_groups.create_user_group uses for UserGroup.owner_id.
    owner_id defaults to created_by when omitted (existing callers that
    predate ownership, and get_or_create_default_document_group's ownerless
    system group, pass created_by=None and no owner_id, landing on
    owner_id=None too - admin-managed-only, same as before this)."""
    owner_id = owner_id if owner_id is not None else created_by
    with get_session() as session:
        if session.query(DocumentGroup).filter(DocumentGroup.name == name).first() is not None:
            raise ValueError("A document group with this name already exists")
        group = DocumentGroup(
            name=name,
            description=description,
            metadata_json=metadata,
            owner_id=owner_id,
            created_by=created_by,
        )
        session.add(group)
        session.flush()
        session.expunge(group)
        return group


def get_document_group(document_group_id: str) -> DocumentGroup | None:
    with get_session() as session:
        group = session.query(DocumentGroup).filter(DocumentGroup.id == document_group_id).one_or_none()
        if group is not None:
            session.expunge(group)
        return group


def list_all_document_groups() -> list[DocumentGroup]:
    with get_session() as session:
        groups = session.query(DocumentGroup).order_by(DocumentGroup.name.asc()).all()
        for group in groups:
            session.expunge(group)
        return groups


def _reachable_document_group_ids(session, user_id: str) -> list[str]:
    user_group_ids = [
        row[0]
        for row in session.query(GroupMembership.user_group_id)
        .filter(GroupMembership.user_id == user_id, GroupMembership.is_deactivated.is_(False))
        .all()
    ]
    if not user_group_ids:
        return []
    return [
        row[0]
        for row in session.query(DocumentGroupUserGroupAssociation.document_group_id)
        .filter(
            DocumentGroupUserGroupAssociation.user_group_id.in_(user_group_ids),
            DocumentGroupUserGroupAssociation.is_deactivated.is_(False),
        )
        .distinct()
        .all()
    ]


def list_reachable_document_groups(user_id: str) -> list[DocumentGroup]:
    """Document Groups reachable via ANY of user_id's active User Groups -
    the read-only list a regular user sees in Document group management
    (ACCESS_CONTROL_DESIGN.md sec.8)."""
    with get_session() as session:
        group_ids = _reachable_document_group_ids(session, user_id)
        if not group_ids:
            return []
        groups = (
            session.query(DocumentGroup).filter(DocumentGroup.id.in_(group_ids)).order_by(DocumentGroup.name.asc()).all()
        )
        for group in groups:
            session.expunge(group)
        return groups


def is_group_reachable_by_user(user_id: str, document_group_id: str) -> bool:
    with get_session() as session:
        return document_group_id in _reachable_document_group_ids(session, user_id)


def list_owned_document_groups(user_id: str) -> list[DocumentGroup]:
    """Document Groups user_id owns (created), regardless of whether any
    User Group has an active association to them yet - an owner must be
    able to see and manage a group they just created before they've
    granted anyone (including themselves) access to query through it."""
    with get_session() as session:
        groups = session.query(DocumentGroup).filter(DocumentGroup.owner_id == user_id).order_by(DocumentGroup.name.asc()).all()
        for group in groups:
            session.expunge(group)
        return groups


def list_visible_document_groups(user_id: str) -> list[DocumentGroup]:
    """The non-admin "list document groups" view: everything user_id owns,
    union-ed with everything reachable through their User Group memberships
    - a plain member sees the groups they've been granted access to (read-
    only, per ACCESS_CONTROL_DESIGN.md sec.7/8) plus their own, but never a
    document group they have no relationship to at all."""
    owned = list_owned_document_groups(user_id)
    reachable = list_reachable_document_groups(user_id)
    by_id = {group.id: group for group in reachable}
    by_id.update({group.id: group for group in owned})
    return sorted(by_id.values(), key=lambda g: g.name)


def update_document_group_fields(
    group_id: str,
    name: str | None,
    description: str | None,
    metadata: dict | None,
    updated_by: str | None,
) -> DocumentGroup:
    with get_session() as session:
        group = session.query(DocumentGroup).filter(DocumentGroup.id == group_id).one_or_none()
        if group is None:
            raise ValueError("Document group not found")
        if name is not None and name != group.name:
            if group.name == DEFAULT_DOCUMENT_GROUP_NAME and group.owner_id is None:
                # The system fallback group is looked up by this exact
                # name (startup, worker, direct-S3-drop ingestion);
                # renaming it would make the next lookup create a
                # second "Default" group.
                raise ValueError("The system Default document group cannot be renamed")
            if session.query(DocumentGroup).filter(DocumentGroup.name == name, DocumentGroup.id != group_id).first():
                raise ValueError("A document group with this name already exists")
            group.name = name
        if description is not None:
            group.description = description
        if metadata is not None:
            group.metadata_json = metadata
        group.updated_by = updated_by
        session.flush()
        session.expunge(group)
        return group


def deactivate_document_group(group_id: str, actor_id: str) -> DocumentGroup:
    """Cascades to this group's DocumentGroupUserGroupAssociation rows only
    - its documents are untouched and immediately reachable again if the
    group is reactivated (ACCESS_CONTROL_DESIGN.md sec.6)."""
    with get_session() as session:
        group = session.query(DocumentGroup).filter(DocumentGroup.id == group_id).one_or_none()
        if group is None:
            raise ValueError("Document group not found")
        if group.is_deactivated:
            session.expunge(group)
            return group
        now = _utcnow()
        session.query(DocumentGroupUserGroupAssociation).filter(
            DocumentGroupUserGroupAssociation.document_group_id == group_id,
            DocumentGroupUserGroupAssociation.is_deactivated.is_(False),
        ).update({"is_deactivated": True, "deactivated_by": actor_id, "deactivated_at": now})
        group.is_deactivated = True
        group.deactivated_by = actor_id
        group.deactivated_at = now
        session.flush()
        session.expunge(group)
        return group


def reactivate_document_group(group_id: str, actor_id: str) -> DocumentGroup:
    with get_session() as session:
        group = session.query(DocumentGroup).filter(DocumentGroup.id == group_id).one_or_none()
        if group is None:
            raise ValueError("Document group not found")
        group.is_deactivated = False
        group.deactivated_by = None
        group.deactivated_at = None
        group.updated_by = actor_id
        session.flush()
        session.expunge(group)
        return group


def grant_association(document_group_id: str, user_group_id: str, created_by: str | None) -> DocumentGroupUserGroupAssociation:
    with get_session() as session:
        if session.query(DocumentGroup).filter(DocumentGroup.id == document_group_id).one_or_none() is None:
            raise ValueError("Document group not found")
        existing = (
            session.query(DocumentGroupUserGroupAssociation)
            .filter(
                DocumentGroupUserGroupAssociation.document_group_id == document_group_id,
                DocumentGroupUserGroupAssociation.user_group_id == user_group_id,
            )
            .one_or_none()
        )
        if existing is not None:
            if existing.is_deactivated:
                existing.is_deactivated = False
                existing.deactivated_by = None
                existing.deactivated_at = None
                session.flush()
                session.expunge(existing)
                return existing
            return existing
        association = DocumentGroupUserGroupAssociation(
            document_group_id=document_group_id, user_group_id=user_group_id, created_by=created_by
        )
        session.add(association)
        session.flush()
        session.expunge(association)
        return association


def revoke_association(document_group_id: str, user_group_id: str, actor_id: str) -> None:
    with get_session() as session:
        association = (
            session.query(DocumentGroupUserGroupAssociation)
            .filter(
                DocumentGroupUserGroupAssociation.document_group_id == document_group_id,
                DocumentGroupUserGroupAssociation.user_group_id == user_group_id,
                DocumentGroupUserGroupAssociation.is_deactivated.is_(False),
            )
            .one_or_none()
        )
        if association is None:
            return
        association.is_deactivated = True
        association.deactivated_by = actor_id
        association.deactivated_at = _utcnow()


def list_associations(document_group_id: str) -> list[DocumentGroupUserGroupAssociation]:
    with get_session() as session:
        associations = (
            session.query(DocumentGroupUserGroupAssociation)
            .filter(
                DocumentGroupUserGroupAssociation.document_group_id == document_group_id,
                DocumentGroupUserGroupAssociation.is_deactivated.is_(False),
            )
            .all()
        )
        for association in associations:
            session.expunge(association)
        return associations


def bump_content_version(document_group_id: str) -> None:
    """Atomic UPDATE...SET content_version = content_version + 1, never
    read-then-write (ACCESS_CONTROL_DESIGN.md sec.5) - makes every cache
    entry computed against this group's old contents unreachable the
    instant its contents change, across every worker/api process."""
    with get_session() as session:
        session.query(DocumentGroup).filter(DocumentGroup.id == document_group_id).update(
            {"content_version": DocumentGroup.content_version + 1}
        )


def resolve_object_keys(document_group_id: str) -> list[str]:
    """The Document Group's member documents, as the object_key values
    actually written into each document's Qdrant points (not
    original_filename) - ACCESS_CONTROL_DESIGN.md sec.4."""
    with get_session() as session:
        return [
            row[0]
            for row in session.query(Document.object_key)
            .filter(Document.document_group_id == document_group_id)
            .all()
        ]


def list_documents_for_user(user_id: str, document_group_id: str | None = None) -> list[Document]:
    """Documents reachable by user_id: either the single named group (if
    it's actually reachable) or the union across every reachable group -
    GET /documents no longer scopes by uploader (ACCESS_CONTROL_DESIGN.md
    sec.4)."""
    with get_session() as session:
        group_ids = _reachable_document_group_ids(session, user_id)
        if document_group_id is not None:
            group_ids = [gid for gid in group_ids if gid == document_group_id]
        if not group_ids:
            return []
        documents = (
            session.query(Document)
            .filter(Document.document_group_id.in_(group_ids))
            .order_by(Document.created_at.desc())
            .all()
        )
        for document in documents:
            session.expunge(document)
        return documents


def user_can_upload(principal: Principal, document_group_id: str) -> bool:
    """A user may upload into a Document Group only if one of their active
    User Groups has an active association with it; Admin is unconditional;
    the anonymous fallback principal never qualifies (identity check, not a
    role check - its role is indistinguishable from a real user's, see
    ACCESS_CONTROL_DESIGN.md sec.5)."""
    if principal.role == "admin":
        return True
    if principal.id == ANONYMOUS_PRINCIPAL.id:
        return False
    with get_session() as session:
        group_ids = [
            row[0]
            for row in session.query(GroupMembership.user_group_id)
            .filter(GroupMembership.user_id == principal.id, GroupMembership.is_deactivated.is_(False))
            .all()
        ]
        if not group_ids:
            return False
        return (
            session.query(DocumentGroupUserGroupAssociation)
            .filter(
                DocumentGroupUserGroupAssociation.document_group_id == document_group_id,
                DocumentGroupUserGroupAssociation.user_group_id.in_(group_ids),
                DocumentGroupUserGroupAssociation.is_deactivated.is_(False),
            )
            .first()
            is not None
        )


def check_query_access(principal: Principal, user_group_id: str, document_group_id: str) -> DocumentGroup:
    """The full chain from ACCESS_CONTROL_DESIGN.md sec.4:
    User -> active GroupMembership -> UserGroup -> active
    DocumentGroupUserGroupAssociation -> DocumentGroup, honoring the
    deactivated flag at every hop. Admin bypasses the chain entirely (but
    the Document Group must still exist). The anonymous fallback principal
    is never permitted on a group-scoped endpoint, checked by identity
    (principal.id), not role, since its role ("user") is indistinguishable
    from a real account's.
    """
    if principal.id == ANONYMOUS_PRINCIPAL.id:
        raise GroupAccessDenied("Anonymous callers may not use group-scoped endpoints")

    with get_session() as session:
        document_group = session.query(DocumentGroup).filter(DocumentGroup.id == document_group_id).one_or_none()
        if document_group is None:
            raise LookupError("Document group not found")

        if principal.role != "admin":
            membership = (
                session.query(GroupMembership)
                .filter(
                    GroupMembership.user_id == principal.id,
                    GroupMembership.user_group_id == user_group_id,
                    GroupMembership.is_deactivated.is_(False),
                )
                .first()
            )
            if membership is None:
                raise GroupAccessDenied("You are not an active member of that User Group")

            association = (
                session.query(DocumentGroupUserGroupAssociation)
                .filter(
                    DocumentGroupUserGroupAssociation.document_group_id == document_group_id,
                    DocumentGroupUserGroupAssociation.user_group_id == user_group_id,
                    DocumentGroupUserGroupAssociation.is_deactivated.is_(False),
                )
                .first()
            )
            if association is None:
                raise GroupAccessDenied("That User Group has no active access grant to this Document Group")

        session.expunge(document_group)
        return document_group


@dataclass
class QueryScope:
    object_keys: list[str]
    content_version: int
    document_group_id: str
    # True when the caller asked for specific files (object_keys is then a
    # subset of the group); False when object_keys is the group's full
    # membership. Retrieval filters Qdrant by document_group_id and only adds
    # the filename list when this is True (app.retrieval.build_query_filter).
    narrowed: bool = False


def resolve_query_scope(
    principal: Principal, user_group_id: str, document_group_id: str, requested_filenames: list[str] | None
) -> QueryScope:
    """Runs the access-control chain, then resolves the Document Group to
    its member object_keys and intersects any client-supplied `filenames`
    narrowing against that resolved set. A name outside the resolved set
    rejects the whole request (never silently dropped - that would let a
    caller probe group membership by filename via a difference in
    results). An empty resolved set (or empty intersection) is returned as
    an empty object_keys list - callers MUST treat that as "zero results",
    never as "no filter" (ACCESS_CONTROL_DESIGN.md sec.4).
    """
    document_group = check_query_access(principal, user_group_id, document_group_id)
    resolved = resolve_object_keys(document_group.id)

    if requested_filenames:
        resolved_set = set(resolved)
        invalid = sorted(set(requested_filenames) - resolved_set)
        if invalid:
            raise ValueError(f"filenames not in this Document Group's resolved set: {invalid}")
        effective = sorted(set(requested_filenames))
    else:
        effective = sorted(resolved)

    return QueryScope(
        object_keys=effective,
        content_version=document_group.content_version,
        document_group_id=document_group.id,
        narrowed=bool(requested_filenames),
    )