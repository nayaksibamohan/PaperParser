"""User Group CRUD, membership, ownership transfer, and onboarding-request
business logic backing ACCESS_CONTROL_DESIGN.md secs.1-3+6. Sits alongside
app/users.py the same way app/query_sessions.py sits alongside app/doc_status.py
- a separate module per major entity family, all built on app/db.py's
get_session()/expunge pattern.

Authorization (is the caller allowed to do this at all - owner vs. admin vs.
plain member) is checked by callers (api.py), matching this codebase's
existing convention (see api.py's own last-active-admin check ahead of
app.users.update_user). Functions here raise plain ValueError for
transactional business-rule violations that can only be checked atomically
alongside the mutation itself (name-uniqueness races, the "don't deactivate
someone's only group" guard, "target must be an active member") - api.py
maps those to 400 responses.
"""

from datetime import datetime, timezone

from sqlalchemy import func

from app.db import get_session
from app.models import GroupMembership, OnboardingRequest, User, UserGroup


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _name_taken_for_owner(session, owner_id: str, name: str, exclude_group_id: str | None = None) -> bool:
    """name must be unique among the groups an owner currently holds -
    checked only at creation/rename time, not retroactively re-enforced
    after an ownership transfer (ACCESS_CONTROL_DESIGN.md sec.2)."""
    query = session.query(UserGroup).filter(UserGroup.owner_id == owner_id, UserGroup.name == name)
    if exclude_group_id is not None:
        query = query.filter(UserGroup.id != exclude_group_id)
    return query.first() is not None


def create_user_group(name: str, description: str | None, owner_id: str, created_by: str | None = None) -> UserGroup:
    """Creates a group and immediately gives its owner an active
    GroupMembership row too - an owner is also implicitly a member for
    purposes of the query-time access chain (ACCESS_CONTROL_DESIGN.md
    sec.4 requires "active GroupMembership", not a separate owner-bypass),
    matching sec.3's "assigns their membership to it" language for the
    onboarding-created case.
    """
    with get_session() as session:
        if _name_taken_for_owner(session, owner_id, name):
            raise ValueError(f"You already have a group named '{name}'")
        group = UserGroup(name=name, description=description, owner_id=owner_id, created_by=created_by)
        session.add(group)
        session.flush()
        
        session.add(GroupMembership(user_id=owner_id, user_group_id=group.id, created_by=created_by))
        session.flush()
        session.expunge(group)
        return group


def get_group(group_id: str) -> UserGroup | None:
    with get_session() as session:
        group = session.query(UserGroup).filter(UserGroup.id == group_id).one_or_none()
        if group is not None:
            session.expunge(group)
        return group


def list_my_groups(user_id: str) -> list[UserGroup]:
    """Every group user_id has an active membership in - including groups
    they own, since owners hold a membership row too. This is the "my
    groups" list (ACCESS_CONTROL_DESIGN.md sec.2); id+name only is exposed
    at the API layer, but the full row is returned here so callers needing
    more (e.g. resolving is_deactivated) don't need a second query."""
    with get_session() as session:
        groups = (
            session.query(UserGroup)
            .join(GroupMembership, GroupMembership.user_group_id == UserGroup.id)
            .filter(GroupMembership.user_id == user_id, GroupMembership.is_deactivated.is_(False))
            .order_by(UserGroup.name.asc())
            .all()
        )
        for group in groups:
            session.expunge(group)
        return groups


def list_all_groups() -> list[UserGroup]:
    """Unfiltered, for Admin's oversight view - Admin can act on any group,
    including ones it isn't itself a member of, so it needs visibility
    beyond its own "my groups" list."""
    with get_session() as session:
        groups = session.query(UserGroup).order_by(UserGroup.name.asc()).all()
        for group in groups:
            session.expunge(group)
        return groups


def get_group_roster(group_id: str) -> list[dict]:
    """Active members of a group, joined with their email where one exists
    - what an owner/admin sees on the group's roster sub-view
    (ACCESS_CONTROL_DESIGN.md sec.8). Each row: user_id, email, is_owner,
    joined_at. Deliberately a LEFT OUTER JOIN to User, not an inner join: a
    service principal's GroupMembership row (e.g. "service:<hash>",
    sec.5) has no corresponding User row at all, and an inner join would
    silently drop that grant from the roster entirely - invisible, not just
    unlabeled.
    """
    with get_session() as session:
        group = session.query(UserGroup).filter(UserGroup.id == group_id).one_or_none()
        if group is None:
            return []
        rows = (
            session.query(GroupMembership.user_id, User.email, GroupMembership.created_at)
            .outerjoin(User, User.id == GroupMembership.user_id)
            .filter(GroupMembership.user_group_id == group_id, GroupMembership.is_deactivated.is_(False))
            .order_by(GroupMembership.created_at.asc())
            .all()
        )
        return [
            {"user_id": user_id, "email": email, "is_owner": user_id == group.owner_id, "joined_at": joined_at}
            for user_id, email, joined_at in rows
        ]


def update_group_fields(
    group_id: str, name: str | None, description: str | None, updated_by: str | None
) -> UserGroup:
    with get_session() as session:
        group = session.query(UserGroup).filter(UserGroup.id == group_id).one_or_none()
        if group is None:
            raise ValueError("Group not found")
        if name is not None and name != group.name:
            if _name_taken_for_owner(session, group.owner_id, name, exclude_group_id=group_id):
                raise ValueError(f"Owner already has a group named '{name}'")
            group.name = name
        if description is not None:
            group.description = description
        group.updated_by = updated_by
        session.flush()
        session.expunge(group)
        return group


def has_active_membership(session, user_id: str, user_group_id: str) -> bool:
    return (
        session.query(GroupMembership)
        .filter(
            GroupMembership.user_id == user_id,
            GroupMembership.user_group_id == user_group_id,
            GroupMembership.is_deactivated.is_(False),
        )
        .first()
        is not None
    )


def can_owner_add_member(session, owner_id: str, target_user_id: str) -> bool:
    """An owner (A) may unilaterally move in any user who already shares
    ANOTHER of A's groups with them - i.e. the target already has an
    active membership in some group A also actively belongs to. Keeps A
    from ever needing to browse/search users outside their own circle
    (ACCESS_CONTROL_DESIGN.md sec.3)."""
    a_group_ids = [
        row[0]
        for row in session.query(GroupMembership.user_group_id)
        .filter(GroupMembership.user_id == owner_id, GroupMembership.is_deactivated.is_(False))
        .all()
    ]
    if not a_group_ids:
        return False
    shared = (
        session.query(GroupMembership)
        .filter(
            GroupMembership.user_id == target_user_id,
            GroupMembership.user_group_id.in_(a_group_ids),
            GroupMembership.is_deactivated.is_(False),
        )
        .first()
    )
    return shared is not None


def add_member(group_id: str, target_user_id: str, actor_id: str, actor_is_admin: bool) -> None:
    with get_session() as session:
        # Same row lock deactivate_group takes, and for the same reason:
        # its is_deactivated check and this one must not interleave.
        group = session.query(UserGroup).filter(UserGroup.id == group_id).with_for_update().one_or_none()
        if group is None or group.is_deactivated:
            raise ValueError("Group not found or inactive")
        if not actor_is_admin and not can_owner_add_member(session, actor_id, target_user_id):
            raise ValueError("Target user must already share another of your groups")
        if has_active_membership(session, target_user_id, group_id):
            return
        session.add(GroupMembership(user_id=target_user_id, user_group_id=group_id, created_by=actor_id))


def remove_member(group_id: str, target_user_id: str, actor_id: str) -> None:
    with get_session() as session:
        group = session.query(UserGroup).filter(UserGroup.id == group_id).one_or_none()
        if group is None:
            raise ValueError("Group not found")
        if target_user_id == group.owner_id:
            raise ValueError("Transfer ownership before removing the owner from their own group")
        membership = (
            session.query(GroupMembership)
            .filter(
                GroupMembership.user_group_id == group_id,
                GroupMembership.user_id == target_user_id,
                GroupMembership.is_deactivated.is_(False),
            )
            .one_or_none()
        )
        if membership is None:
            return
            
        # A member can belong to several groups - only block the removal if
        # this is the one keeping them above zero (ACCESS_CONTROL_DESIGN.md
        # sec.2's "every user must belong to at least one group" invariant).
        other_active_count = (
            session.query(GroupMembership)
            .filter(
                GroupMembership.user_id == target_user_id,
                GroupMembership.is_deactivated.is_(False),
                GroupMembership.user_group_id != group_id,
            )
            .count()
        )
        if other_active_count == 0:
            raise ValueError("Cannot remove a user's only remaining group")
        membership.is_deactivated = True
        membership.deactivated_by = actor_id
        membership.deactivated_at = _utcnow()


def transfer_ownership(group_id: str, new_owner_id: str, actor_id: str, actor_is_admin: bool) -> UserGroup:
    with get_session() as session:
        group = session.query(UserGroup).filter(UserGroup.id == group_id).one_or_none()
        if group is None:
            raise ValueError("Group not found")
        if not actor_is_admin and actor_id != group.owner_id:
            raise ValueError("Only the current owner or an admin may transfer ownership")
        if not has_active_membership(session, new_owner_id, group_id):
            raise ValueError("New owner must be an active member of the group")
        group.owner_id = new_owner_id
        group.updated_by = actor_id
        session.flush()
        session.expunge(group)
        return group


def deactivate_group(group_id: str, actor_id: str, actor_is_admin: bool) -> UserGroup:
    """Cascades to the group's GroupMembership and
    DocumentGroupUserGroupAssociation rows, blocked if it's any member's
    only active group (ACCESS_CONTROL_DESIGN.md sec.6). The guard check and
    the cascade run inside this one get_session() transaction, against a
    row lock (with_for_update) taken on the group itself - Postgres allows
    genuinely concurrent writers rather than serializing them for us, so a
    concurrent add_member (which takes the same row lock before its own
    is_deactivated check) can't interleave with this one: whichever
    transaction acquires the lock first runs to completion before the
    other proceeds.
    """
    from app.models import DocumentGroupUserGroupAssociation

    with get_session() as session:
        group = session.query(UserGroup).filter(UserGroup.id == group_id).with_for_update().one_or_none()
        if group is None:
            raise ValueError("Group not found")
        if group.is_deactivated:
            session.expunge(group)
            return group
        if not actor_is_admin and actor_id != group.owner_id:
            raise ValueError("Only the group's owner or an admin may deactivate it")
            
        active_member_ids = [
            row[0]
            for row in session.query(GroupMembership.user_id)
            .filter(GroupMembership.user_group_id == group_id, GroupMembership.is_deactivated.is_(False))
            .all()
        ]
        for user_id in active_member_ids:
            other_active_count = (
                session.query(func.count(GroupMembership.id))
                .filter(
                    GroupMembership.user_id == user_id,
                    GroupMembership.is_deactivated.is_(False),
                    GroupMembership.user_group_id != group_id,
                )
                .scalar()
            )
            if other_active_count == 0:
                raise ValueError("Cannot deactivate: at least one member has no other active group")
                
        now = _utcnow()
        session.query(GroupMembership).filter(
            GroupMembership.user_group_id == group_id, GroupMembership.is_deactivated.is_(False)
        ).update({"is_deactivated": True, "deactivated_by": actor_id, "deactivated_at": now})
        session.query(DocumentGroupUserGroupAssociation).filter(
            DocumentGroupUserGroupAssociation.user_group_id == group_id,
            DocumentGroupUserGroupAssociation.is_deactivated.is_(False)
        ).update({"is_deactivated": True, "deactivated_by": actor_id, "deactivated_at": now})
        
        group.is_deactivated = True
        group.deactivated_by = actor_id
        group.deactivated_at = now
        session.flush()
        session.expunge(group)
        return group


def _longest_active_admin(session) -> User | None:
    return (
        session.query(User)
        .filter(User.role == "admin", User.is_active.is_(True))
        .order_by(User.created_at.asc())
        .first()
    )


def on_user_deactivated(user_id: str, actor_id: str) -> None:
    """Cascades for deactivating a User account (ACCESS_CONTROL_DESIGN.md
    sec.6): their memberships go inactive, any group they owned transfers
    to the longest-active Admin (no GroupMembership row created for that
    admin - it manages the group via the sec.1 system-wide override
    instead), and their own pending OnboardingRequests are rejected.
    Distinct from the last-active-admin invariant (sec.1), which is
    enforced by the caller (api.py) before this runs.
    """
    now = _utcnow()
    with get_session() as session:
        session.query(GroupMembership).filter(
            GroupMembership.user_id == user_id, GroupMembership.is_deactivated.is_(False)
        ).update({"is_deactivated": True, "deactivated_by": actor_id, "deactivated_at": now})
        
        owned_groups = (
            session.query(UserGroup)
            .filter(UserGroup.owner_id == user_id, UserGroup.is_deactivated.is_(False))
            .all()
        )
        if owned_groups:
            admin = _longest_active_admin(session)
            if admin is not None:
                for group in owned_groups:
                    group.owner_id = admin.id
                    group.updated_by = actor_id
                    
        session.query(OnboardingRequest).filter(
            OnboardingRequest.requested_by == user_id, OnboardingRequest.status == "PENDING"
        ).update({"status": "REJECTED", "reviewed_by": actor_id, "reviewed_at": now, "decision_notes": "Requester account deactivated"})


# --- Onboarding requests


def create_onboarding_request(requested_by: str, target_email: str, target_user_group_id: str) -> OnboardingRequest:
    with get_session() as session:
        if session.query(User).filter(User.email == target_email).first() is not None:
            raise ValueError("A user with this email already exists")
        group = session.query(UserGroup).filter(UserGroup.id == target_user_group_id).one_or_none()
        if group is None or group.owner_id != requested_by or group.is_deactivated:
            raise ValueError("Target group must be one of your own, currently-active groups")
        request = OnboardingRequest(
            requested_by=requested_by, target_email=target_email, target_user_group_id=target_user_group_id
        )
        session.add(request)
        session.flush()
        session.expunge(request)
        return request


def list_pending_onboarding_requests() -> list[OnboardingRequest]:
    with get_session() as session:
        requests = (
            session.query(OnboardingRequest)
            .filter(OnboardingRequest.status == "PENDING")
            .order_by(OnboardingRequest.created_at.asc())
            .all()
        )
        for request in requests:
            session.expunge(request)
        return requests


def list_onboarding_requests_for_group(group_id: str) -> list[OnboardingRequest]:
    with get_session() as session:
        requests = (
            session.query(OnboardingRequest)
            .filter(OnboardingRequest.target_user_group_id == group_id)
            .order_by(OnboardingRequest.created_at.desc())
            .all()
        )
        for request in requests:
            session.expunge(request)
        return requests


def get_onboarding_request(request_id: str) -> OnboardingRequest | None:
    with get_session() as session:
        request = session.query(OnboardingRequest).filter(OnboardingRequest.id == request_id).one_or_none()
        if request is not None:
            session.expunge(request)
        return request


def reject_onboarding_request(request_id: str, reviewer_id: str, decision_notes: str | None) -> OnboardingRequest:
    with get_session() as session:
        request = session.query(OnboardingRequest).filter(OnboardingRequest.id == request_id).one_or_none()
        if request is None:
            raise ValueError("Request not found")
        if request.status != "PENDING":
            raise ValueError("Request has already been decided")
        request.status = "REJECTED"
        request.reviewed_by = reviewer_id
        request.reviewed_at = _utcnow()
        request.decision_notes = decision_notes
        session.flush()
        session.expunge(request)
        return request


def approve_onboarding_request(request_id: str, reviewer_id: str, password: str) -> tuple[OnboardingRequest, User]:
    """Atomic: creates the User and its GroupMembership in the same
    transaction as marking the request APPROVED, re-validating at that
    exact moment that the target group is still owned by the requester and
    still active (ACCESS_CONTROL_DESIGN.md sec.3) - if not, the whole
    transaction rolls back (get_session()'s exception handling) and the
    request is left PENDING for Admin to re-examine, rather than silently
    creating an account with no group.
    """
    from app.auth import hash_password

    with get_session() as session:
        request = session.query(OnboardingRequest).filter(OnboardingRequest.id == request_id).one_or_none()
        if request is None:
            raise ValueError("Request not found")
        if request.status != "PENDING":
            raise ValueError("Request has already been decided")
            
        group = session.query(UserGroup).filter(UserGroup.id == request.target_user_group_id).one_or_none()
        if group is None or group.owner_id != request.requested_by or group.is_deactivated:
            raise ValueError("Target group is no longer owned by the requester, or is no longer active")
        if session.query(User).filter(User.email == request.target_email).first() is not None:
            raise ValueError("A user with this email already exists")
            
        user = User(email=request.target_email, password_hash=hash_password(password), created_by=reviewer_id)
        session.add(user)
        session.flush()
        session.add(GroupMembership(user_id=user.id, user_group_id=group.id, created_by=reviewer_id))
        
        request.status = "APPROVED"
        request.reviewed_by = reviewer_id
        request.reviewed_at = _utcnow()
        session.flush()
        session.expunge(request)
        session.expunge(user)
        return request, user
