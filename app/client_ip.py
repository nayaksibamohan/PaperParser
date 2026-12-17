"""The caller's IP address, for abuse controls (login throttling).

By default this is the TCP peer, which cannot be forged. Behind reverse proxies
(web nginx -> gateway -> api) the peer is just the last proxy, so when
TRUSTED_PROXY_COUNT says how many proxies append to X-Forwarded-For, the
address that many entries from the END of that header is the client. Taking the
LEFTMOST entry instead would let a caller choose their own address by sending
the header themselves. If the header has fewer entries than expected the chain
isn't what we configured, so fall back to the peer rather than guess.
"""

from starlette.requests import Request

from app.config import settings


def client_ip(request: Request) -> str:
    peer = request.client.host if request.client else "unknown"
    hops = settings.trusted_proxy_count
    if hops <= 0:
        return peer
    forwarded = [part.strip() for part in request.headers.get("x-forwarded-for", "").split(",") if part.strip()]
    if len(forwarded) >= hops:
        return forwarded[-hops]
    return peer
