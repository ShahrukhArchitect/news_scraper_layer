import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from process_schedule_queue import schedule_single_post

HOST = "127.0.0.1"
PORT = 8787
QUEUE_HTML = Path("view_queue.html")


class ScheduleHandler(BaseHTTPRequestHandler):
    def _set_cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self):
        self.send_response(204)
        self._set_cors()
        self.end_headers()

    def do_GET(self):
        if self.path in ("/", "/view_queue.html"):
            if QUEUE_HTML.exists():
                data = QUEUE_HTML.read_bytes()
                self.send_response(200)
                self._set_cors()
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_error(404, "view_queue.html not found")
        else:
            self.send_error(404, "Not found")

    def do_POST(self):
        if self.path != "/schedule-post":
            self.send_error(404, "Not found")
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw_body.decode("utf-8"))
        except Exception:
            body = {}

        post_id = str(body.get("post_id") or "").strip()
        if not post_id:
            self._json_response(400, {"ok": False, "error": "post_id missing"})
            return

        try:
            result = schedule_single_post(post_id)
            self._json_response(200, result)
        except Exception as exc:
            self._json_response(500, {"ok": False, "error": str(exc)})

    def _json_response(self, status_code: int, payload: dict):
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self._set_cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, format, *args):
        return


if __name__ == "__main__":
    server = ThreadingHTTPServer((HOST, PORT), ScheduleHandler)
    print(f"Schedule trigger server running at http://{HOST}:{PORT}/view_queue.html")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()