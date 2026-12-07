// The entire backend-coupling surface of this app: every other module goes
// through this file to reach the API, never constructs a URL or reads the
// stored token itself. See the plan's "separate module" note - this is the
// one file that knows the API exists at a particular origin.

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000'

const TOKEN_STORAGE_KEY = 'paperparser_token'

export function getToken(): string | null {
    return localStorage.getItem(TOKEN_STORAGE_KEY)
}

export function setToken(token: string): void {
    localStorage.setItem(TOKEN_STORAGE_KEY, token)
}

export function clearToken(): void {
    localStorage.removeItem(TOKEN_STORAGE_KEY)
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

function authHeaders(): HeadersInit {
    const token = getToken()
    return token ? { Authorization: `Bearer ${token}` } : {}
}

export async function apiGet<T>(path: string): Promise<T> {
    const response = await fetch(`${API_BASE_URL}${path}`, { headers: { ...authHeaders() } })
    return handleResponse<T>(response)
}

export async function apiSend<T>(
    method: 'POST' | 'PATCH' | 'DELETE',
    path: string,
    body?: unknown,
): Promise<T> {
    const response = await fetch(`${API_BASE_URL}${path}`, {
        method,
        headers: { 'Content-Type': 'application/json', ...authHeaders() },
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
    const response = await fetch(`${API_BASE_URL}${path}`, {
        method: 'POST',
        headers: { ...authHeaders() }, // no Content-Type - the browser sets the multipart boundary itself
        body: formData,
    })
    return handleResponse<T>(response)
}

/** Browsers' EventSource API can't set custom request headers, so the
 * token travels as a query parameter instead - the backend's
 * get_current_principal explicitly supports this for exactly this reason
 * (see app/auth.py). Never used for anything but opening an SSE stream. */
export function sseUrl(path: string): string {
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
    const response = await fetch(`${API_BASE_URL}${path}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...authHeaders() },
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
