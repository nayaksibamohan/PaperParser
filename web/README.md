# # PaperParser — web

The React frontend, deliberately a separate module from the Python backend:
own `package.json`, own build, own container. The only coupling is an HTTP
contract — this app never shares an import, a filesystem mount, or a
reverse-proxy config with the API. See `src/api/client.ts` for the entire
backend-facing surface.

## Local development

```bash
npm install
npm run dev
```

Requires the backend running separately (e.g. `docker-compose up api worker
qdrant localstack` from the repo root) and reachable at the URL configured
in `.env.development` (`VITE_API_BASE_URL`, defaults to
`http://localhost:8000`). The backend's `FRONTEND_ORIGIN` setting (see the
repo root's `.env.example`) must match wherever this dev server actually
runs (`http://localhost:5173` by default) for CORS to allow it.

## Build

```bash
npm run build    # tsc -b && vite build -> dist/
npm run lint
```

## Docker

`Dockerfile` is a two-stage build: compile with `node:20-alpine`, serve the
static output with `nginx:alpine`. `VITE_API_BASE_URL` is a build arg baked
into the compiled JS (Vite inlines `import.meta.env.VITE_*` at build time,
not read at container runtime) — see the repo root's `docker-compose.yml`
for how it's set for the `web` service there.

## Structure

- `src/api/` — `client.ts` (fetch wrapper, token storage, the `?token=`
  query-param fallback for `EventSource`), `endpoints.ts` (one typed
  function per backend route), `types.ts` (mirrors `app/schemas.py` by
  hand — the two are kept in sync manually, not via codegen, since this
  repo has no shared build step between the two modules).
- `src/auth/` — `AuthProvider.tsx` + `useAuth.ts` (split into separate
  files, along with `authContext.ts`, specifically so Vite's Fast Refresh
  can hot-swap each independently instead of falling back to a full page
  reload on every edit).
- `src/pages/` — one file per route: Login, Upload (drag-drop + the live
  per-document stage timeline), Query (session sidebar + chat), Admin
  (Users/Documents/Sessions/Costs tabs).
- `src/components/` — shared pieces used across pages (status/cost badges,
  the nav shell, the `EventSource`-driven stage timeline).
