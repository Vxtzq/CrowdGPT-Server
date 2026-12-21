"""Which address a request came from.

Forwarding headers (CF-Connecting-IP, X-Forwarded-For) are believed only when the socket peer is a
trusted proxy listed in CROWDGPT_TRUSTED_PROXIES; anyone else could forge them.
"""
import ipaddress
import os

from starlette.requests import Request


def parse_cidrs(raw):
    nets = []
    for part in (raw or "").split(","):
        part = part.strip()
        if not part: continue
        try: nets.append(ipaddress.ip_network(part, strict=False))
        except Exception: pass
    return nets


TRUSTED_PROXY_NETS = parse_cidrs(os.getenv("CROWDGPT_TRUSTED_PROXIES", ""))


def peer_in_trusted(request: Request) -> bool:
    peer = request.client.host if request.client else ""
    try: a = ipaddress.ip_address(peer)
    except Exception: return False
    return any(a in n for n in TRUSTED_PROXY_NETS)


def get_client_ip(request: Request) -> str:
    if peer_in_trusted(request):
        cf = request.headers.get("cf-connecting-ip")
        if cf: return cf.strip()
        fwd = request.headers.get("x-forwarded-for")
        if fwd:
            for hop in reversed([h.strip() for h in fwd.split(",") if h.strip()]):
                try:
                    if not any(ipaddress.ip_address(hop) in n for n in TRUSTED_PROXY_NETS): return hop
                except Exception: continue
    return request.client.host if request.client else "unknown"
