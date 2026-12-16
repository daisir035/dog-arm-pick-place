"""Loopback JSON over HTTP, shared by the board's clients and the PC's services."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

OPENER = build_opener(ProxyHandler({}))  # The SSH tunnel is local; never route it through a proxy.


def post(url, body=b'', headers=None, *, timeout, name):
    """POST and decode the JSON reply; a service's own error text becomes the RuntimeError."""
    try:
        with OPENER.open(Request(url, data=body, headers=headers or {}, method='POST'), timeout=timeout) as response:
            return json.loads(response.read())
    except HTTPError as error:
        detail = error.read().decode('utf-8', errors='replace')
        try:
            detail = json.loads(detail)['error']
        except (ValueError, KeyError, TypeError):
            pass
        raise RuntimeError(f'{name} failed: {detail}') from None
    except (URLError, OSError) as error:
        raise RuntimeError(f'{name} service unreachable ({error}); start it from the console') from None


def serve(port, routes):
    """Serve POST `routes` {path: fn(body, headers) -> dict} on loopback.

    Bad input answers 400, a refused request (RuntimeError) 422, anything else 500.
    """
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.connection.settimeout(30.)
            try:
                body = self.rfile.read(int(self.headers.get('Content-Length', '0')))
                route = routes.get(self.path)
                status, result = (404, dict(error='unknown endpoint')) if route is None else (200, route(body, self.headers))
            except (ValueError, KeyError, OSError) as error:
                status, result = 400, dict(error=str(error))
            except RuntimeError as error:
                status, result = 422, dict(error=str(error))
            except Exception as error:
                status, result = 500, dict(error=f'{type(error).__name__}: {error}')
            data = json.dumps(result, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    return HTTPServer(('127.0.0.1', port), Handler)
