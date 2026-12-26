"""Read-only report web app, served on 127.0.0.1 only.

Server-rendered HTML and CSS, no JavaScript framework. All log content is
auto-escaped, a strict Content-Security-Policy is set, the Host header is
checked, and nothing is loaded from the internet. Light and dark mode come
from a CSS media query, and the layout works on narrow screens.
"""

from __future__ import annotations

from pathlib import Path

import jinja2
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from ..store import Store

WEB_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"

_ALLOWED_HOSTS = {"127.0.0.1", "localhost", "[::1]", "::1"}

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'self'; img-src 'self'; "
        "script-src 'none'; form-action 'none'; base-uri 'none'; "
        "frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}

env = jinja2.Environment(
    loader=jinja2.FileSystemLoader(str(TEMPLATES_DIR)),
    autoescape=True,  # every log value is escaped, no exceptions
)


def _check_host(request: Request) -> bool:
    host = request.headers.get("host", "")
    name = host.rsplit(":", 1)[0] if ":" in host else host
    return name.lower() in _ALLOWED_HOSTS


def _render(template: str, **context: object) -> HTMLResponse:
    html = env.get_template(template).render(**context)
    response = HTMLResponse(html)
    for key, value in SECURITY_HEADERS.items():
        response.headers[key] = value
    return response


async def index(request: Request) -> HTMLResponse:
    if not _check_host(request):
        return _forbidden(request)
    with Store() as store:
        runs = store.list(limit=200)
    return _render("list.html", runs=runs, request=request)


async def run_detail(request: Request) -> HTMLResponse:
    if not _check_host(request):
        return _forbidden(request)
    try:
        run_id = int(request.path_params["run_id"])
    except (KeyError, ValueError):
        return _not_found(request)
    with Store() as store:
        result = store.get(run_id)
    if result is None:
        return _not_found(request)
    return _render("detail.html", result=result, request=request)


async def health(request: Request) -> PlainTextResponse:
    return PlainTextResponse("ok")


async def host_echo(request: Request) -> JSONResponse:
    """Diagnostic endpoint: shows what host header arrived (no data)."""
    return JSONResponse({"host": request.headers.get("host", "")})


def _forbidden(request: Request) -> HTMLResponse:
    response = _render(
        "error.html", title="Blocked", message="This report page only serves 127.0.0.1."
    )
    response.status_code = 403
    return response


def _not_found(request: Request) -> HTMLResponse:
    response = _render("error.html", title="Not found", message="No stored check with that id.")
    response.status_code = 404
    return response


routes = [
    Route("/", index),
    Route("/runs/{run_id:int}", run_detail),
    Route("/health", health),
    Route("/host-echo", host_echo),
    Mount("/static", app=StaticFiles(directory=str(STATIC_DIR))),
]

app = Starlette(routes=routes)


__all__ = ["SECURITY_HEADERS", "app"]
