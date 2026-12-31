"""The benchmark page: one HTML file, served live at /bench or written out with the data inside."""

import json
from pathlib import Path

TEMPLATE = Path(__file__).parent.parent / "web" / "bench.html"
SLOT = "__BENCH_DATA__"
STATIC_CSP = ('<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
              "script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'\">")


def page(data=None):
    """data None: the page fetches api/bench. Otherwise the data is embedded and nothing is fetched."""
    html = TEMPLATE.read_text(encoding="utf-8")
    body = "null"
    if data is not None:
        # "<" is escaped so no string in the data can close the script element
        body = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
        html = html.replace('<meta charset="utf-8">', '<meta charset="utf-8">\n' + STATIC_CSP, 1)
    return html.replace(SLOT, body, 1)
