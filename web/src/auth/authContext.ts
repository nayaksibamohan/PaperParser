import { createContext } from 'react'
import type { MeResponse } from '../api/types'

export interface AuthContextValue {
    user: MeResponse | null
    isLoading: boolean
    login: (email: string, password: string) => Promise<void>
    logout: () => void
}

// Split into its own file (no component, no hook) so Vite's Fast Refresh
// can hot-swap AuthProvider.tsx and useAuth.ts independently - a file
// mixing a component export with other exports forces a full page reload
// on every edit instead of a clean hot-swap, which was actively
// interfering with manual browser testing during development.
export const AuthContext = createContext<AuthContextValue | undefined>(undefined)
