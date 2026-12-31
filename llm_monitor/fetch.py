"""Bounded HTTP GET that never follows redirects, so an API key stays with the server it was meant for."""

import json
import urllib.error
import urllib.request

MAX_BYTES = 8 * 1024 * 1024


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


# No proxy: every target is a local or explicitly configured server.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)


def get(url, key="", accept="*/*", timeout=3.0):
    """Return (status, body text). Status 0 means the server could not be reached."""
    headers = {"Accept": accept, "User-Agent": "llm-monitor"}
    if key:
        headers["Authorization"] = "Bearer " + key
    try:
        with _OPENER.open(urllib.request.Request(url, headers=headers), timeout=timeout) as resp:
            return resp.status, resp.read(MAX_BYTES).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        e.close()
        return e.code, ""
    except (OSError, ValueError):
        return 0, ""


def parse_json(text):
    try:
        return json.loads(text)
    except ValueError:
        return None
