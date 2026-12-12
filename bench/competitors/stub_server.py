#!/usr/bin/env python3
"""A fake OpenAI-compatible engine process for the sweep driver's tests.

It is a separate process so a test can start, signal and kill it like a real
engine. It logs its lifecycle to `--events` (one line per event) and can be
told to start late, never answer, exit at once, ignore SIGTERM or die on the
first chat request. No model, no GPU.

    stub_server.py --port 9000 --name a --events /tmp/events.log
"""

import argparse
import hashlib
import http.server
import json
import os
import signal
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--name", default="stub")
    ap.add_argument("--events", required=True)
    ap.add_argument("--tokens", type=int, default=4)
    ap.add_argument("--variant", default="", help="changes the generated text")
    ap.add_argument("--startup-delay", type=float, default=0.0)
    ap.add_argument("--never-bind", action="store_true")
    ap.add_argument("--exit-code", type=int, default=None, help="exit at once with this code")
    ap.add_argument("--ignore-term", action="store_true")
    ap.add_argument("--crash-on-chat", action="store_true")
    a = ap.parse_args()

    def event(kind, extra=""):
        with open(a.events, "a") as f:
            f.write(f"{kind} {a.name} {os.getpid()} {time.time():.3f} {extra}\n")

    event("start")
    if a.exit_code is not None:
        sys.exit(a.exit_code)

    def on_term(signum, frame):
        event("term")
        if not a.ignore_term:
            event("stop")
            os._exit(0)

    signal.signal(signal.SIGTERM, on_term)
    time.sleep(a.startup_delay)
    if a.never_bind:
        while True:
            time.sleep(1)

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"data": []}')

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            system = next((m["content"] for m in body["messages"] if m["role"] == "system"), "")
            if a.crash_on_chat:
                event("crash")
                os._exit(7)
            event("chat", system.replace(" ", "_"))
            if not body.get("stream"):
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"choices": [{"message": {"content": "ok"}}]}')
                return
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            seed = hashlib.sha256((system + a.variant).encode()).hexdigest()[:6]
            n = min(body.get("max_tokens") or a.tokens, a.tokens)
            for i in range(n):
                time.sleep(0.002)
                ev = {"choices": [{"index": 0, "delta": {"content": f"{seed}{i} "}}]}
                self.wfile.write(("data: " + json.dumps(ev) + "\n\n").encode())
            final = {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                     "usage": {"prompt_tokens": 7, "completion_tokens": n}}
            self.wfile.write(("data: " + json.dumps(final) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    httpd.daemon_threads = True
    event("ready")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
