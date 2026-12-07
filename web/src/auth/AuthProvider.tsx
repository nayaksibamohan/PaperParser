import { useEffect, useState, type ReactNode } from 'react'
import { clearToken, getToken, setToken as storeToken } from '../api/client'
import { login as loginRequest, me as meRequest } from '../api/endpoints'
import type { MeResponse } from '../api/types'
import { AuthContext } from './authContext'

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<MeResponse | null>(null)
  const [isLoading, setIsLoading] = useState(true)

  useEffect(() => {
    if (!getToken()) {
      setIsLoading(false)
      return
    }
    let ignore = false
    meRequest()
      .then((loadedUser) => {
        if (!ignore) setUser(loadedUser)
      })
      .catch(() => {
        // getToken() found something, but it's not valid - api/client's
        // handleResponse already cleared it and redirected on the 401.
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
    storeToken(token.access_token)
    setUser(await meRequest())
  }

  function logout() {
    clearToken()
    setUser(null)
    window.location.assign('/login')
  }

  return <AuthContext.Provider value={{ user, isLoading, login, logout }}>{children}</AuthContext.Provider>
}
