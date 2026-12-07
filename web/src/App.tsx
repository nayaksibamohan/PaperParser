import { Navigate, Route, BrowserRouter, Routes } from 'react-router-dom'
import { AuthProvider } from './auth/AuthProvider'
import { RequireAuth } from './auth/RequireAuth'
import { Layout } from './components/Layout'
import { AdminPage } from './pages/AdminPage'
import { LoginPage } from './pages/LoginPage'
import { QueryPage } from './pages/QueryPage'
import { UploadPage } from './pages/UploadPage'

export default function App() {
  return (
    <BrowserRouter>
      <AuthProvider>
        <Routes>
          <Route path="/login" element={<LoginPage />} />

          <Route element={<RequireAuth />}>
            <Route element={<Layout />}>
              <Route path="/" element={<Navigate to="/query" replace />} />
              <Route path="/upload" element={<UploadPage />} />
              <Route path="/query" element={<QueryPage />} />
              {/* Reachable by any signed-in user, not just Admin - AdminPage
                  itself shows only "User Groups"/"Document Groups" (read-only,
                  own-groups-only) to a non-admin caller, per
                  ACCESS_CONTROL_DESIGN.md sec.7/8. */}
              <Route path="/admin" element={<AdminPage />} />
            </Route>
          </Route>

          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </AuthProvider>
    </BrowserRouter>
  )
}
