import pytest

from app.models import GroupMembership, OnboardingRequest, UserGroup
from app.user_groups import (
    add_member,
    approve_onboarding_request,
    create_onboarding_request,
    create_user_group,
    deactivate_group,
    get_group,
    get_group_roster,
    list_all_groups,
    list_my_groups,
    on_user_deactivated,
    reject_onboarding_request,
    remove_member,
    transfer_ownership,
    update_group_fields,
)
from app.users import create_user
from tests.conftest import reset_app_db


@pytest.fixture(autouse=True)
def tmp_db():
    reset_app_db()


def test_create_user_group_also_gives_the_owner_a_membership_row():
    group = create_user_group("Team A", "desc", owner_id="owner-1", created_by="owner-1")

    assert group.owner_id == "owner-1"
    my_groups = list_my_groups("owner-1")
    assert [g.id for g in my_groups] == [group.id]


def test_create_user_group_rejects_duplicate_name_for_the_same_owner():
    create_user_group("Team A", None, owner_id="owner-1", created_by="owner-1")
    with pytest.raises(ValueError):
        create_user_group("Team A", None, owner_id="owner-1", created_by="owner-1")


def test_create_user_group_allows_the_same_name_for_different_owners():
    a = create_user_group("Team A", None, owner_id="owner-1", created_by="owner-1")
    b = create_user_group("Team A", None, owner_id="owner-2", created_by="owner-2")
    assert a.id != b.id


def test_list_my_groups_includes_both_owned_and_member_groups():
    owned = create_user_group("Owned", None, owner_id="user-1", created_by="user-1")
    other_owner_group = create_user_group("Joined", None, owner_id="owner-2", created_by="owner-2")
    add_member(other_owner_group.id, "user-1", "user-2", actor_is_admin=True)

    my_groups = {g.id for g in list_my_groups("user-1")}
    assert my_groups == {owned.id, other_owner_group.id}


def test_list_all_groups_is_unscoped():
    create_user_group("A", None, owner_id="owner-1", created_by="owner-1")
    create_user_group("B", None, owner_id="owner-2", created_by="owner-2")
    assert len(list_all_groups()) == 2


def test_get_group_roster_marks_the_owner():
    group = create_user_group("Team", None, owner_id="owner-1", created_by="owner-1")
    add_member(group.id, "member-1", "owner-1", actor_is_admin=True)

    roster = {row["user_id"]: row for row in get_group_roster(group.id)}
    assert roster["owner-1"]["is_owner"] is True
    assert roster["member-1"]["is_owner"] is False


def test_update_group_fields_renames_and_rejects_owner_name_collision():
    group_a = create_user_group("Team A", None, owner_id="owner-1", created_by="owner-1")
    create_user_group("Beta", None, owner_id="owner-1", created_by="owner-1")

    renamed = update_group_fields(group_a.id, "Gamma", "new desc", updated_by="owner-1")
    assert renamed.name == "Gamma"
    assert renamed.description == "new desc"

    with pytest.raises(ValueError):
        update_group_fields(group_a.id, "Beta", None, updated_by="owner-1")


# --- add_member -------------------------------------------------------------


def test_owner_can_add_a_user_who_shares_another_of_their_groups():
    owner_group = create_user_group("Owner's group", None, owner_id="owner-1", created_by="owner-1")
    shared_group = create_user_group("Shared", None, owner_id="owner-1", created_by="owner-1")
    add_member(owner_group.id, "target", "owner-1", actor_is_admin=True) # target already in owner_group

    add_member(shared_group.id, "target", "owner-1", actor_is_admin=False)

    assert "target" in {row["user_id"] for row in get_group_roster(shared_group.id)}


def test_owner_cannot_add_a_user_with_no_shared_group():
    group = create_user_group("Team", None, owner_id="owner-1", created_by="owner-1")
    with pytest.raises(ValueError):
        add_member(group.id, "stranger", "owner-1", actor_is_admin=False)


def test_admin_can_add_any_user_unrestricted():
    group = create_user_group("Team", None, owner_id="owner-1", created_by="owner-1")
    add_member(group.id, "stranger", "admin-1", actor_is_admin=True)
    assert "stranger" in {row["user_id"] for row in get_group_roster(group.id)}


def test_add_member_is_idempotent_for_an_already_active_member():
    group = create_user_group("Team", None, owner_id="owner-1", created_by="owner-1")
    add_member(group.id, "member-1", "admin-1", actor_is_admin=True)
    add_member(group.id, "member-1", "admin-1", actor_is_admin=True)
    assert len([row for row in get_group_roster(group.id) if row["user_id"] == "member-1"]) == 1


# --- remove_member ----------------------------------------------------------


def test_cannot_remove_the_owner_without_transferring_first():
    group = create_user_group("Team", None, owner_id="owner-1", created_by="owner-1")
    with pytest.raises(ValueError):
        remove_member(group.id, "owner-1", "admin-1")


def test_cannot_remove_a_users_only_remaining_group():
    group = create_user_group("Team", None, owner_id="owner-1", created_by="owner-1")
    add_member(group.id, "member-1", "owner-1", actor_is_admin=True)
    with pytest.raises(ValueError):
        remove_member(group.id, "member-1", "owner-1")


def test_can_remove_a_member_who_has_another_active_group():
    group = create_user_group("Team", None, owner_id="owner-1", created_by="owner-1")
    create_user_group("Personal", None, owner_id="member-1", created_by="member-1")
    add_member(group.id, "member-1", "owner-1", actor_is_admin=True)

    remove_member(group.id, "member-1", "owner-1")

    assert "member-1" not in {row["user_id"] for row in get_group_roster(group.id)}


# --- transfer_ownership -----------------------------------------------------


def test_owner_can_transfer_to_an_active_member():
    group = create_user_group("Team", None, owner_id="owner-1", created_by="owner-1")
    add_member(group.id, "member-1", "owner-1", actor_is_admin=True)

    updated = transfer_ownership(group.id, "member-1", "owner-1", actor_is_admin=False)
    assert updated.owner_id == "member-1"


def test_owner_cannot_transfer_to_a_non_member():
    group = create_user_group("Team", None, owner_id="owner-1", created_by="owner-1")
    with pytest.raises(ValueError):
        transfer_ownership(group.id, "stranger", "owner-1", actor_is_admin=False)


def test_non_owner_non_admin_cannot_transfer():
    group = create_user_group("Team", None, owner_id="owner-1", created_by="owner-1")
    add_member(group.id, "member-1", "owner-1", actor_is_admin=True)
    with pytest.raises(ValueError):
        transfer_ownership(group.id, "member-1", "member-1", actor_is_admin=False)


def test_admin_can_force_transfer_to_any_active_member():
    group = create_user_group("Team", None, owner_id="owner-1", created_by="owner-1")
    add_member(group.id, "member-1", "owner-1", actor_is_admin=True)

    updated = transfer_ownership(group.id, "member-1", "admin-1", actor_is_admin=True)
    assert updated.owner_id == "member-1"


# --- deactivate_group --------------------------------------------------------


def test_deactivate_group_cascades_memberships_and_associations():
    from app.document_groups import create_document_group, grant_association, list_associations

    group = create_user_group("Team", None, owner_id="owner-1", created_by="owner-1")
    create_user_group("Owner's other group", None, owner_id="owner-1", created_by="owner-1") # owner's other group
    create_user_group("Personal", None, owner_id="member-1", created_by="member-1") # member's other group
    add_member(group.id, "member-1", "owner-1", actor_is_admin=True)
    doc_group = create_document_group("Docs", None, None, created_by="owner-1")
    grant_association(doc_group.id, group.id, created_by="owner-1")

    deactivated = deactivate_group(group.id, "owner-1", actor_is_admin=False)

    assert deactivated.is_deactivated is True
    assert get_group_roster(group.id) == []
    assert list_associations(doc_group.id) == []


def test_deactivate_group_blocked_if_a_member_has_no_other_active_group():
    group = create_user_group("Team", None, owner_id="owner-1", created_by="owner-1")
    add_member(group.id, "member-1", "owner-1", actor_is_admin=True) # member-1's ONLY group

    with pytest.raises(ValueError):
        deactivate_group(group.id, "owner-1", actor_is_admin=False)


def test_deactivate_group_is_idempotent():
    group = create_user_group("Team", None, owner_id="owner-1", created_by="owner-1")
    create_user_group("Owner's other group", None, owner_id="owner-1", created_by="owner-1")
    deactivate_group(group.id, "owner-1", actor_is_admin=False)
    again = deactivate_group(group.id, "owner-1", actor_is_admin=False)
    assert again.is_deactivated is True


def test_deactivate_group_blocked_if_the_owner_has_no_other_active_group():
    """The owner holds a membership row too (sec.1/3) - deactivating their
    only group would leave them groupless just like any other member, so
    the guard applies to the owner exactly the same way."""
    group = create_user_group("Team", None, owner_id="owner-1", created_by="owner-1")
    with pytest.raises(ValueError):
        deactivate_group(group.id, "owner-1", actor_is_admin=False)


def test_non_owner_non_admin_cannot_deactivate():
    group = create_user_group("Team", None, owner_id="owner-1", created_by="owner-1")
    with pytest.raises(ValueError):
        deactivate_group(group.id, "stranger", actor_is_admin=False)


# --- on_user_deactivated ----------------------------------------------------


def test_on_user_deactivated_transfers_owned_groups_to_the_longest_active_admin():
    admin_early = create_user("early-admin@example.com", "password123", role="admin")
    create_user("later-admin@example.com", "password123", role="admin")
    group = create_user_group("Team", None, owner_id="owner-1", created_by="owner-1")

    on_user_deactivated("owner-1", "some-actor")

    refreshed = get_group(group.id)
    assert refreshed.owner_id == admin_early.id
    # The admin manages it via the system-wide override, not a membership row.
    assert admin_early.id not in {row["user_id"] for row in get_group_roster(group.id)}


def test_on_user_deactivated_deactivates_memberships_and_rejects_pending_requests():
    owner_group = create_user_group("Owner group", None, owner_id="owner-1", created_by="owner-1")
    member_group = create_user_group("Other", None, owner_id="owner-2", created_by="owner-2")
    add_member(member_group.id, "owner-1", "owner-2", actor_is_admin=True)
    request = create_onboarding_request("owner-1", "brandnew@example.com", owner_group.id)

    create_user("admin-x@example.com", "password123", role="admin")
    on_user_deactivated("owner-1", "admin-x")

    assert "owner-1" not in {row["user_id"] for row in get_group_roster(member_group.id)}
    from app.user_groups import get_onboarding_request

    assert get_onboarding_request(request.id).status == "REJECTED"


# --- Onboarding requests ----------------------------------------------------


def test_create_onboarding_request_rejects_an_email_already_taken():
    create_user("taken@example.com", "password123")
    group = create_user_group("Team", None, owner_id="owner-1", created_by="owner-1")
    with pytest.raises(ValueError):
        create_onboarding_request("owner-1", "taken@example.com", group.id)


def test_create_onboarding_request_rejects_a_group_the_requester_does_not_own():
    group = create_user_group("Team", None, owner_id="someone-else", created_by="someone-else")
    with pytest.raises(ValueError):
        create_onboarding_request("owner-1", "new@example.com", group.id)


def test_approve_onboarding_request_creates_user_and_membership_atomically():
    group = create_user_group("Team", None, owner_id="owner-1", created_by="owner-1")
    request = create_onboarding_request("owner-1", "new@example.com", group.id)

    decided, user = approve_onboarding_request(request.id, "admin-1", "password123")

    assert decided.status == "APPROVED"
    assert user.email == "new@example.com"
    assert user.id in {row["user_id"] for row in get_group_roster(group.id)}


def test_approve_onboarding_request_fails_if_group_ownership_changed_since_request():
    group = create_user_group("Team", None, owner_id="owner-1", created_by="owner-1")
    request = create_onboarding_request("owner-1", "new@example.com", group.id)

    # Ownership moves elsewhere between request and approval.
    add_member(group.id, "someone-else", "owner-1", actor_is_admin=True)
    transfer_ownership(group.id, "someone-else", "owner-1", actor_is_admin=False)

    with pytest.raises(ValueError):
        approve_onboarding_request(request.id, "admin-1", "password123")

    from app.user_groups import get_onboarding_request

    assert get_onboarding_request(request.id).status == "PENDING"


def test_approve_onboarding_request_twice_raises_on_the_second_call():
    group = create_user_group("Team", None, owner_id="owner-1", created_by="owner-1")
    request = create_onboarding_request("owner-1", "new@example.com", group.id)
    approve_onboarding_request(request.id, "admin-1", "password123")

    with pytest.raises(ValueError):
        approve_onboarding_request(request.id, "admin-1", "password123")


def test_reject_onboarding_request_records_the_decision():
    group = create_user_group("Team", None, owner_id="owner-1", created_by="owner-1")
    request = create_onboarding_request("owner-1", "new@example.com", group.id)

    rejected = reject_onboarding_request(request.id, "admin-1", "not needed")

    assert rejected.status == "REJECTED"
    assert rejected.decision_notes == "not needed"
    assert rejected.reviewed_by == "admin-1"
