import { useEffect, useState, type ReactNode } from 'react'
import { clearToken, refreshSession, setToken as storeToken } from '../api/client'
import { login as loginRequest, logout as logoutRequest, me as meRequest } from '../api/endpoints'
import type { MeResponse } from '../api/types'
import { AuthContext } from './authContext'

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<MeResponse | null>(null)
  const [isLoading, setIsLoading] = useState(true)

  useEffect(() => {
    // The access token only lives in memory, so after a reload there is none:
    // resume the session from the HttpOnly refresh cookie, if there is one.
    let ignore = false
    refreshSession()
      .then((ok) => (ok ? meRequest() : null))
      .then((loadedUser) => {
        if (!ignore) setUser(loadedUser)
      })
      .catch(() => {
        if (!ignore) setUser(null)
      })
      .finally(() => {
        if (!ignore) setIsLoading(false)
      })
    return () => {
      ignore = true
    }
  }, [])

  async function login(email: string, password: string) {
    const token = await loginRequest(email, password)
    storeToken(token.access_token, token.expires_in)
    setUser(await meRequest())
  }

  function logout() {
    // Best effort: the server revokes the session and clears the cookie. Even if
    // that call fails we still drop the local token and leave.
    logoutRequest()
      .catch(() => undefined)
      .finally(() => {
        clearToken()
        setUser(null)
        window.location.assign('/login')
      })
  }

  return <AuthContext.Provider value={{ user, isLoading, login, logout }}>{children}</AuthContext.Provider>
}
