import { NavLink, Outlet } from 'react-router-dom'
import { useAuth } from '../auth/useAuth'

export function Layout() {
  const { user, logout } = useAuth()

  return (
    <div className="app-shell">
      <header className="app-header">
        <span className="app-title">PaperParser</span>
        <nav className="app-nav">
          <NavLink to="/upload" className={({ isActive }) => (isActive ? 'active' : '')}>
            Upload
          </NavLink>
          <NavLink to="/query" className={({ isActive }) => (isActive ? 'active' : '')}>
            Query
          </NavLink>
          {/* Reachable by any signed-in user (not just Admin) - it's also
              where a plain user manages their own User Groups, per
              ACCESS_CONTROL_DESIGN.md sec.7/8. */}
          <NavLink to="/admin" className={({ isActive }) => (isActive ? 'active' : '')}>
            {user?.role === 'admin' ? 'Admin' : 'Groups'}
          </NavLink>
        </nav>
        <div className="app-user">
          <span className="app-user-email">{user?.email}</span>
          <button type="button" className="btn btn-secondary" onClick={logout}>
            Log out
          </button>
        </div>
      </header>
      <main className="app-main">
        <Outlet />
      </main>
    </div>
  )
}
