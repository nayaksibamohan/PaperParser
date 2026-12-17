import pytest

from app.auth import ANONYMOUS_PRINCIPAL, Principal
from app.document_groups import (
    GroupAccessDenied,
    bump_content_version,
    check_query_access,
    create_document_group,
    deactivate_document_group,
    get_document_group,
    get_or_create_default_document_group,
    grant_association,
    is_group_reachable_by_user,
    list_all_document_groups,
    list_associations,
    list_documents_for_user,
    list_owned_document_groups,
    list_reachable_document_groups,
    list_visible_document_groups,
    reactivate_document_group,
    resolve_object_keys,
    resolve_query_scope,
    revoke_association,
    update_document_group_fields,
    user_can_upload,
)
from app.doc_status import create_document
from app.user_groups import add_member, create_user_group
from tests.conftest import reset_app_db


@pytest.fixture(autouse=True)
def tmp_db():
    reset_app_db()


def _principal(user_id: str, role: str = "user") -> Principal:
    return Principal(id=user_id, email=f"{user_id}@example.com", role=role)


def test_get_or_create_default_document_group_is_idempotent():
    a = get_or_create_default_document_group()
    b = get_or_create_default_document_group()
    assert a.id == b.id


def test_get_or_create_default_document_group_has_no_owner():
    """The system-created "Default" bucket has no single human owner -
    admin-managed-only, same as every Document Group was before ownership
    existed (app.models.DocumentGroup's docstring)."""
    group = get_or_create_default_document_group()
    assert group.owner_id is None


def test_create_document_group_defaults_owner_to_created_by():
    group = create_document_group("Docs", None, None, created_by="user-1")
    assert group.owner_id == "user-1"


def test_create_document_group_explicit_owner_overrides_created_by():
    group = create_document_group("Docs", None, None, created_by="admin-1", owner_id="user-1")
    assert group.owner_id == "user-1"


def test_create_document_group_rejects_duplicate_name_globally():
    create_document_group("Docs", None, None, created_by="admin-1")
    with pytest.raises(ValueError):
        create_document_group("Docs", None, None, created_by="admin-1")


def test_the_system_default_document_group_cannot_be_renamed():
    default = get_or_create_default_document_group()
    with pytest.raises(ValueError, match="cannot be renamed"):
        update_document_group_fields(default.id, "Shared", None, None, updated_by="admin-1")
    assert get_or_create_default_document_group().id == default.id


def test_update_document_group_fields_rename_succeeds_and_frees_the_old_name():
    group = create_document_group("Old", None, None, created_by="admin-1")
    update_document_group_fields(group.id, "New", None, None, updated_by="admin-1")
    assert create_document_group("Old", None, None, created_by="admin-1").id != group.id


def test_update_document_group_fields_rejects_name_collision():
    create_document_group("A", None, None, created_by="admin-1")
    b = create_document_group("B", None, None, created_by="admin-1")
    with pytest.raises(ValueError):
        update_document_group_fields(b.id, "A", None, None, updated_by="admin-1")


def test_update_document_group_fields_updates_metadata():
    group = create_document_group("A", "desc", {"k": "v1"}, created_by="admin-1")
    updated = update_document_group_fields(group.id, None, None, {"k": "v2"}, updated_by="admin-1")
    assert updated.metadata_json == {"k": "v2"}


def test_list_reachable_document_groups_scopes_via_membership():
    user_group = create_user_group("UG", None, owner_id="user-1", created_by="user-1")
    reachable = create_document_group("Reachable", None, None, created_by="admin-1")
    unreachable = create_document_group("Unreachable", None, None, created_by="admin-1")
    grant_association(reachable.id, user_group.id, created_by="admin-1")

    groups = list_reachable_document_groups("user-1")

    assert {g.id for g in groups} == {reachable.id}
    assert is_group_reachable_by_user("user-1", reachable.id) is True
    assert is_group_reachable_by_user("user-1", unreachable.id) is False


def test_list_owned_document_groups_returns_only_groups_the_user_owns():
    create_document_group("Mine", None, None, created_by="user-1")
    create_document_group("Also mine", None, None, created_by="user-1")
    create_document_group("Someone else's", None, None, created_by="user-2")

    owned = list_owned_document_groups("user-1")
    assert {g.name for g in owned} == {"Mine", "Also mine"}


def test_list_visible_document_groups_unions_owned_and_reachable():
    user_group = create_user_group("UG", None, owner_id="user-1", created_by="user-1")
    owned_but_not_granted = create_document_group("Mine", None, None, created_by="user-1")
    granted_but_not_owned = create_document_group("Granted", None, None, created_by="user-2")
    grant_association(granted_but_not_owned.id, user_group.id, created_by="user-2")
    neither = create_document_group("Neither", None, None, created_by="user-2")

    visible = list_visible_document_groups("user-1")

    assert {g.id for g in visible} == {owned_but_not_granted.id, granted_but_not_owned.id}
    assert neither.id not in {g.id for g in visible}


def test_deactivate_document_group_cascades_associations_but_not_documents():
    user_group = create_user_group("UG", None, owner_id="user-1", created_by="user-1")
    doc_group = create_document_group("Docs", None, None, created_by="admin-1")
    grant_association(doc_group.id, user_group.id, created_by="admin-1")
    create_document("obj1.pdf", "obj1.pdf", "user-1", document_group_id=doc_group.id)

    deactivate_document_group(doc_group.id, "admin-1")

    assert list_associations(doc_group.id) == []
    assert resolve_object_keys(doc_group.id) == ["obj1.pdf"]


def test_reactivate_document_group_clears_the_deactivated_flag():
    doc_group = create_document_group("Docs", None, None, created_by="admin-1")
    deactivate_document_group(doc_group.id, "admin-1")
    reactivated = reactivate_document_group(doc_group.id, "admin-1")
    assert reactivated.is_deactivated is False


def test_grant_association_reactivates_a_previously_revoked_grant():
    user_group = create_user_group("UG", None, owner_id="user-1", created_by="user-1")
    doc_group = create_document_group("Docs", None, None, created_by="admin-1")
    grant_association(doc_group.id, user_group.id, created_by="admin-1")
    revoke_association(doc_group.id, user_group.id, "admin-1")
    assert list_associations(doc_group.id) == []

    grant_association(doc_group.id, user_group.id, created_by="admin-1")
    assert len(list_associations(doc_group.id)) == 1


def test_revoke_association_is_a_no_op_if_not_active():
    user_group = create_user_group("UG", None, owner_id="user-1", created_by="user-1")
    doc_group = create_document_group("Docs", None, None, created_by="admin-1")
    revoke_association(doc_group.id, user_group.id, "admin-1")  # never granted
    assert list_associations(doc_group.id) == []


def test_bump_content_version_increments_atomically():
    doc_group = create_document_group("Docs", None, None, created_by="admin-1")
    assert doc_group.content_version == 0
    bump_content_version(doc_group.id)
    bump_content_version(doc_group.id)
    assert get_document_group(doc_group.id).content_version == 2


def test_list_documents_for_user_scopes_to_reachable_groups():
    user_group = create_user_group("UG", None, owner_id="user-1", created_by="user-1")
    doc_group = create_document_group("Docs", None, None, created_by="admin-1")
    grant_association(doc_group.id, user_group.id, created_by="admin-1")
    create_document("obj1.pdf", "obj1.pdf", "user-1", document_group_id=doc_group.id)
    other_group = create_document_group("Other", None, None, created_by="admin-1")
    create_document("obj2.pdf", "obj2.pdf", "user-2", document_group_id=other_group.id)

    documents = list_documents_for_user("user-1", None)
    assert [d.object_key for d in documents] == ["obj1.pdf"]

    scoped = list_documents_for_user("user-1", doc_group.id)
    assert [d.object_key for d in scoped] == ["obj1.pdf"]

    unreachable_scoped = list_documents_for_user("user-1", other_group.id)
    assert unreachable_scoped == []


# --- user_can_upload


def test_user_can_upload_admin_bypasses_unconditionally():
    doc_group = create_document_group("Docs", None, None, created_by="admin-1")
    assert user_can_upload(_principal("admin-1", role="admin"), doc_group.id) is True


def test_user_can_upload_denies_anonymous():
    doc_group = create_document_group("Docs", None, None, created_by="admin-1")
    assert user_can_upload(ANONYMOUS_PRINCIPAL, doc_group.id) is False


def test_user_can_upload_requires_an_active_association():
    user_group = create_user_group("UG", None, owner_id="user-1", created_by="user-1")
    doc_group = create_document_group("Docs", None, None, created_by="admin-1")

    assert user_can_upload(_principal("user-1"), doc_group.id) is False

    grant_association(doc_group.id, user_group.id, created_by="admin-1")
    assert user_can_upload(_principal("user-1"), doc_group.id) is True


# --- check_query_access / resolve_query_scope


def test_check_query_access_denies_anonymous():
    doc_group = create_document_group("Docs", None, None, created_by="admin-1")
    with pytest.raises(GroupAccessDenied):
        check_query_access(ANONYMOUS_PRINCIPAL, "any-group", doc_group.id)


def test_check_query_access_raises_lookup_error_for_missing_document_group():
    with pytest.raises(LookupError):
        check_query_access(_principal("user-1"), "ug-1", "does-not-exist")


def test_check_query_access_admin_bypasses_the_chain():
    doc_group = create_document_group("Docs", None, None, created_by="admin-1")
    result = check_query_access(_principal("admin-1", role="admin"), "nonexistent-user-group", doc_group.id)
    assert result.id == doc_group.id


def test_check_query_access_denies_a_user_not_in_the_named_user_group():
    user_group = create_user_group("UG", None, owner_id="user-1", created_by="user-1")
    doc_group = create_document_group("Docs", None, None, created_by="admin-1")
    grant_association(doc_group.id, user_group.id, created_by="admin-1")

    with pytest.raises(GroupAccessDenied):
        check_query_access(_principal("stranger"), user_group.id, doc_group.id)


def test_check_query_access_denies_when_the_user_group_has_no_grant():
    user_group = create_user_group("UG", None, owner_id="user-1", created_by="user-1")
    doc_group = create_document_group("Docs", None, None, created_by="admin-1")
    # No grant_association call - user-1 is a member of UG, but UG has no
    # access to doc_group.

    with pytest.raises(GroupAccessDenied):
        check_query_access(_principal("user-1"), user_group.id, doc_group.id)


def test_check_query_access_allows_the_fully_granted_chain():
    user_group = create_user_group("UG", None, owner_id="user-1", created_by="user-1")
    doc_group = create_document_group("Docs", None, None, created_by="admin-1")
    grant_association(doc_group.id, user_group.id, created_by="admin-1")

    result = check_query_access(_principal("user-1"), user_group.id, doc_group.id)
    assert result.id == doc_group.id


def test_resolve_query_scope_empty_group_returns_empty_object_keys():
    user_group = create_user_group("UG", None, owner_id="user-1", created_by="user-1")
    doc_group = create_document_group("Docs", None, None, created_by="admin-1")
    grant_association(doc_group.id, user_group.id, created_by="admin-1")

    scope = resolve_query_scope(_principal("user-1"), user_group.id, doc_group.id, None)
    assert scope.object_keys == []


def test_resolve_query_scope_intersects_requested_filenames():
    user_group = create_user_group("UG", None, owner_id="user-1", created_by="user-1")
    doc_group = create_document_group("Docs", None, None, created_by="admin-1")
    grant_association(doc_group.id, user_group.id, created_by="admin-1")
    create_document("a.pdf", "a.pdf", "user-1", document_group_id=doc_group.id)
    create_document("b.pdf", "b.pdf", "user-1", document_group_id=doc_group.id)

    scope = resolve_query_scope(_principal("user-1"), user_group.id, doc_group.id, ["a.pdf"])
    assert scope.object_keys == ["a.pdf"]

    full_scope = resolve_query_scope(_principal("user-1"), user_group.id, doc_group.id, None)
    assert full_scope.object_keys == ["a.pdf", "b.pdf"]


def test_resolve_query_scope_rejects_a_filename_outside_the_resolved_set():
    """A caller can't probe group membership by filename via a difference
    in results - the whole request is rejected, not silently narrowed
    (ACCESS_CONTROL_DESIGN.md sec.4)."""
    user_group = create_user_group("UG", None, owner_id="user-1", created_by="user-1")
    doc_group = create_document_group("Docs", None, None, created_by="admin-1")
    grant_association(doc_group.id, user_group.id, created_by="admin-1")
    create_document("a.pdf", "a.pdf", "user-1", document_group_id=doc_group.id)

    with pytest.raises(ValueError):
        resolve_query_scope(_principal("user-1"), user_group.id, doc_group.id, ["a.pdf", "outside-scope.pdf"])


def test_resolve_query_scope_includes_content_version():
    doc_group = create_document_group("Docs", None, None, created_by="admin-1")
    bump_content_version(doc_group.id)

    scope = resolve_query_scope(_principal("admin-1", role="admin"), "ug-1", doc_group.id, None)
    assert scope.content_version == 1