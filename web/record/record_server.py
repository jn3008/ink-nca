"""Serve web/ and save frames from the recorder page (record/index.html).

    python3 web/record/record_server.py      # then open http://localhost:8766/record/

The page can't write files itself, so it sends each PNG here. Folders typed in the page are
relative to the repository root unless absolute (~ works). Listens on localhost only.
"""
import http.server
import json
import os
import re
import sys
import urllib.parse
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent
ROOT = WEB.parent
NAME = re.compile(r"^z\d{3,}\.png$")


def folder(q):
    d = Path(os.path.expanduser(q.get("dir", [""])[0].strip()))
    if not str(d) or str(d) == ".":
        raise ValueError("no output folder given")
    return d if d.is_absolute() else ROOT / d


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(WEB), **k)

    def reply(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):  # always serve the latest page and weights
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path != "/info":
            return super().do_GET()
        try:  # where frames would go, and how many z*.png are already there
            d = folder(urllib.parse.parse_qs(u.query))
            n = len([f for f in d.iterdir() if NAME.match(f.name)]) if d.is_dir() else 0
            self.reply(200, {"dir": str(d), "existing": n})
        except Exception as e:
            self.reply(400, {"error": str(e)})

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        if u.path != "/save":
            return self.reply(404, {"error": "unknown endpoint"})
        try:
            q = urllib.parse.parse_qs(u.query)
            name = q.get("name", [""])[0]
            if not NAME.match(name):
                raise ValueError(f"bad file name {name!r}")
            d = folder(q)
            d.mkdir(parents=True, exist_ok=True)
            data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if not data.startswith(b"\x89PNG"):
                raise ValueError("not a PNG")
            (d / name).write_bytes(data)
            self.reply(200, {"saved": str(d / name)})
        except Exception as e:
            self.reply(400, {"error": str(e)})

    def log_message(self, fmt, *args):  # quiet: one line per saved frame would flood the terminal
        if not self.path.startswith("/save"):
            super().log_message(fmt, *args)


if __name__ == "__main__":
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 8766
    for port in range(first, first + 50):  # if the port is taken (another recorder running), use the next free one
        try:
            server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    else:
        sys.exit(f"no free port between {first} and {first + 49}")
    print(f"recorder: http://localhost:{port}/record/  (frames saved relative to {ROOT})", flush=True)
    server.serve_forever()
