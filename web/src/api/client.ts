// The entire backend-coupling surface of this app: every other module goes
// through this file to reach the API, never constructs a URL or reads the
// stored token itself. See the plan's "separate module" note - this is the
// one file that knows the API exists at a particular origin.

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000'

// The access token lives in memory ONLY - never localStorage/sessionStorage, which
// any script injected into the page (XSS) could read and exfiltrate. A reload
// therefore starts without one; it is recovered from the HttpOnly refresh
// cookie (refreshSession below), which page JavaScript cannot read at all.
let accessToken: string | null = null
let accessTokenExpiresAt = 0

// Renew this long before expiry when opening a long-lived connection (SSE), which
// can't be retried transparently the way a normal request can.
const EXPIRY_SKEW_MS = 60_000

export function getToken(): string | null {
    return accessToken
}

export function setToken(token: string, expiresInSeconds?: number): void {
    accessToken = token
    accessTokenExpiresAt = expiresInSeconds ? Date.now() + expiresInSeconds * 1000 : 0
}

export function clearToken(): void {
    accessToken = null
    accessTokenExpiresAt = 0
}

let refreshInFlight: Promise<boolean> | null = null

/** Trades the refresh cookie for a new access token (the server also rotates the
 * cookie). Single-flight: concurrent callers share one request, because the
 * refresh token is single-use and a second simultaneous attempt would look like
 * a replay. Resolves false when there is no valid session to resume. */
export function refreshSession(): Promise<boolean> {
    if (!refreshInFlight) {
        refreshInFlight = doRefresh().finally(() => {
            refreshInFlight = null
        })
    }
    return refreshInFlight
}

async function doRefresh(): Promise<boolean> {
    for (let attempt = 0; attempt < 2; attempt++) {
        try {
            const response = await fetch(`${API_BASE_URL}/auth/refresh`, {
                method: 'POST',
                credentials: 'include', // sends the cookie (and lets the rotated one be stored) cross-origin in dev
            })
            if (response.ok) {
                const body = (await response.json()) as { access_token: string; expires_in?: number }
                setToken(body.access_token, body.expires_in)
                return true
            }
            if (response.status !== 401) break
        } catch {
            break // network error: not a verdict on the session
        }
        // 401 can be a benign race with another tab that rotated the cookie a
        // moment ago; its new cookie arrives shortly, so try once more.
        if (attempt === 0) await new Promise((resolve) => setTimeout(resolve, 400))
    }
    clearToken()
    return false
}

/** Makes sure a usable access token exists, refreshing if it is missing or about
 * to expire. For callers that cannot retry on a 401 (EventSource). */
export async function ensureFreshToken(): Promise<boolean> {
    if (accessToken && (accessTokenExpiresAt === 0 || accessTokenExpiresAt - Date.now() > EXPIRY_SKEW_MS)) return true
    return refreshSession()
}

export class ApiError extends Error {
    status: number
    detail: unknown

    constructor(status: number, detail: unknown) {
        super(typeof detail === 'string' ? detail : `Request failed with status ${status}`)
        this.status = status
        this.detail = detail
    }
}

async function handleResponse<T>(response: Response): Promise<T> {
    if (response.status === 401) {
        // The stored token is missing, invalid, or expired - there is no
        // recovering from this short of logging in again, so clear it and
        // send the user back to /login rather than letting every caller
        // handle a 401 individually.
        clearToken()
        if (window.location.pathname !== '/login') {
            window.location.assign('/login')
        }
    }

    if (!response.ok) {
        let detail: unknown = response.statusText
        try {
            const body = await response.json()
            detail = body.detail ?? body
        } catch {
            // Response body wasn't JSON - fall back to statusText above.
        }
        throw new ApiError(response.status, detail)
    }

    if (response.status === 204) {
        return undefined as T
    }
    return (await response.json()) as T
}

function withAuth(init: RequestInit = {}): RequestInit {
    const headers = new Headers(init.headers)
    const token = getToken()
    if (token) headers.set('Authorization', `Bearer ${token}`)
    return { ...init, headers }
}

/** fetch + bearer token + one transparent retry: a 401 on an ordinary request
 * usually just means the 15-minute access token expired, so renew it from the
 * refresh cookie and replay the request once. Auth endpoints are never retried
 * (a 401 from /auth/login is a wrong password, not an expired session). */
async function authedFetch(path: string, init: RequestInit = {}): Promise<Response> {
    const isAuthPath = path.startsWith('/auth/')
    const options: RequestInit = isAuthPath ? { ...init, credentials: 'include' } : init
    const url = `${API_BASE_URL}${path}`
    let response = await fetch(url, withAuth(options))
    if (response.status === 401 && !isAuthPath && (await refreshSession())) {
        response = await fetch(url, withAuth(options))
    }
    return response
}

export async function apiGet<T>(path: string): Promise<T> {
    const response = await authedFetch(path)
    return handleResponse<T>(response)
}

export async function apiSend<T>(
    method: 'POST' | 'PUT' | 'PATCH' | 'DELETE',
    path: string,
    body?: unknown,
): Promise<T> {
    const response = await authedFetch(path, {
        method,
        headers: { 'Content-Type': 'application/json' },
        body: body === undefined ? undefined : JSON.stringify(body),
    })
    return handleResponse<T>(response)
}


export async function apiUpload<T>(path: string, file: File, fields?: Record<string, string>): Promise<T> {
    const formData = new FormData()
    formData.append('file', file)
    if (fields) {
        for (const [key, value] of Object.entries(fields)) {
            formData.append(key, value)
        }
    }
    // No Content-Type header - the browser sets the multipart boundary itself.
    const response = await authedFetch(path, { method: 'POST', body: formData })
    return handleResponse<T>(response)
}

/** Browsers' EventSource API can't set custom request headers, so the
 * token travels as a query parameter instead - the backend's
 * get_current_principal explicitly supports this for exactly this reason
 * (see app/auth.py). Never used for anything but opening an SSE stream.
 * Async because an EventSource cannot retry a 401 the way fetch() can: the
 * access token is renewed first if it is missing or about to expire. */
export async function sseUrl(path: string): Promise<string> {
    await ensureFreshToken()
    const token = getToken()
    // API_BASE_URL may be relative ("/api" behind nginx); new URL() throws
    // on a relative string without a base, so resolve against this origin.
    const url = new URL(`${API_BASE_URL}${path}`, window.location.origin)
    if (token) url.searchParams.set('token', token)
    return url.toString()
}

/** POSTs a JSON body and reads a server-sent-event style response
 * (`data: {...}` lines) incrementally, calling onEvent once per parsed
 * event. EventSource can't be used here: it only supports GET and can't
 * send a JSON body. Resolves when the stream ends; rejects with ApiError
 * for a non-2xx response (e.g. 400/403/404 raised before streaming starts). */
export async function apiStream<E>(
    path: string,
    body: unknown,
    onEvent: (event: E) => void,
    signal?: AbortSignal,
): Promise<void> {
    const response = await authedFetch(path, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
        signal,
    })
    if (!response.ok) {
        await handleResponse<unknown>(response) // always throws for a non-2xx response
    }
    if (!response.body) {
        throw new ApiError(response.status, 'This browser does not support streaming responses')
    }

    const handleLine = (rawLine: string) => {
        const line = rawLine.trim()
        if (!line.startsWith('data:')) return
        try {
            onEvent(JSON.parse(line.slice('data:'.length).trim()) as E)
        } catch {
            // Ignore a line that isn't valid JSON rather than abort the whole stream.
        }
    }

    const reader = response.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''
    for (;;) {
        const { done, value } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n')
        buffer = lines.pop() ?? ''
        lines.forEach(handleLine)
    }
    buffer += decoder.decode()
    handleLine(buffer)
}
