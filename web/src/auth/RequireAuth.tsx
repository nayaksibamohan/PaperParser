import { Navigate, Outlet } from 'react-router-dom'
import { useAuth } from './useAuth'

export function RequireAuth() {
    const { user, isLoading } = useAuth()

    if (isLoading) return <div className="page-loading">Loading...</div>
    if (!user) return <Navigate to="/login" replace />
    return <Outlet />
}

/** client-side only - a UX convenience so a non-admin never even sees the
 * admin nav link/page shell. The real security boundary is server-side:
 * every /admin/* route is independently gated by require_admin regardless
 * of what this component does. */
export function RequireAdmin() {
    const { user } = useAuth()

    if (user?.role !== 'admin') return <Navigate to="/" replace />
    return <Outlet />
}
