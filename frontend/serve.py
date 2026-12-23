"""Local multi-page frontend server with same-origin FastAPI proxy & allowlisted read-only assets.

Serves `frontend/` on http://127.0.0.1:8501 without modifying any v1 API code.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

FRONTEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = FRONTEND_DIR.parent
API_BASE = "http://127.0.0.1:8000"
HOST = "127.0.0.1"
PORT = 8501

ALLOWLIST_JSON: dict[str, Path] = {
    "/data/phase4_results.json": PROJECT_ROOT / "reports" / "phase4_results.json",
    "/data/decision.json": PROJECT_ROOT / "models" / "decision.json",
    "/data/val_samples.json": FRONTEND_DIR / "data" / "val_samples.json",
    "/data/analytics_curves.json": FRONTEND_DIR / "data" / "analytics_curves.json",
}

ALLOWLIST_ASSETS: dict[str, Path] = {
    "/assets/v1/class_imbalance.png": PROJECT_ROOT / "reports" / "figures" / "class_imbalance.png",
    "/assets/v1/pr_curves_thresholds.png": PROJECT_ROOT / "reports" / "figures" / "pr_curves_thresholds.png",
    "/assets/v1/lof_metrics_vs_threshold.png": PROJECT_ROOT / "reports" / "figures" / "lof_metrics_vs_threshold.png",
    "/assets/v1/test_confusion_matrices.png": PROJECT_ROOT / "reports" / "figures" / "test_confusion_matrices.png",
    "/assets/v1/val_vs_test_comparison.png": PROJECT_ROOT / "reports" / "figures" / "val_vs_test_comparison.png",
    "/assets/v2/v2_comparison.png": PROJECT_ROOT / "reports" / "v2_figures" / "v2_comparison.png",
}


class WorkbenchHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(FRONTEND_DIR), **kwargs)

    def _send_file(self, path: Path, content_type: str) -> None:
        if not path.exists():
            self.send_error(404, f"Missing file: {path.name}")
            return
        payload = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _proxy(self, method: str) -> None:
        target = API_BASE + self.path[len("/api") :]
        body = None
        if method == "POST":
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
        headers = {"Content-Type": self.headers.get("Content-Type", "application/json")}
        req = urllib.request.Request(target, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
                self.send_response(resp.status)
                self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        except urllib.error.HTTPError as err:
            data = err.read()
            self.send_response(err.code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except Exception as exc:
            err_body = json.dumps(
                {"detail": f"Could not reach FastAPI backend at {API_BASE}: {exc}"}
            ).encode("utf-8")
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err_body)))
            self.end_headers()
            self.wfile.write(err_body)

    def _send_val_sample_csv(self) -> None:
        samples_path = FRONTEND_DIR / "data" / "val_samples.json"
        if not samples_path.exists():
            self.send_error(404, "Missing val_samples.json")
            return
        items = json.loads(samples_path.read_text())
        cols = ["TransactionID"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
        lines = [",".join(cols)]
        for item in items:
            vals = [item["id"]] + [str(item["features"][f"V{i}"]) for i in range(1, 29)] + [
                str(item["features"]["Amount"]),
                str(item["true_label"]),
            ]
            lines.append(",".join(vals))
        payload = ("\n".join(lines) + "\n").encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/csv; charset=utf-8")
        self.send_header("Content-Disposition", 'attachment; filename="validation_sample_25.csv"')
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        path_only = self.path.split("?", 1)[0]
        if path_only.startswith("/api/"):
            self._proxy("GET")
            return
        if path_only == "/data/val_sample.csv":
            self._send_val_sample_csv()
            return
        if path_only in ALLOWLIST_JSON:
            self._send_file(ALLOWLIST_JSON[path_only], "application/json; charset=utf-8")
            return
        if path_only in ALLOWLIST_ASSETS:
            self._send_file(ALLOWLIST_ASSETS[path_only], "image/png")
            return
        if path_only in ("/", "/index.html"):
            self._send_file(FRONTEND_DIR / "index.html", "text/html; charset=utf-8")
            return
        if path_only in ("/styles.css", "/app.js"):
            ctype = "text/css; charset=utf-8" if path_only.endswith(".css") else "application/javascript; charset=utf-8"
            self._send_file(FRONTEND_DIR / path_only.lstrip("/"), ctype)
            return
        if path_only == "/vendor/chart.umd.min.js":
            self._send_file(FRONTEND_DIR / "vendor" / "chart.umd.min.js", "application/javascript; charset=utf-8")
            return
        self.send_error(404)

    def do_POST(self) -> None:
        if self.path.startswith("/api/"):
            self._proxy("POST")
            return
        self.send_error(404)

    def log_message(self, format: str, *args) -> None:
        return


if __name__ == "__main__":
    server = ThreadingHTTPServer((HOST, PORT), WorkbenchHandler)
    print(f"FraudOps Workbench running at http://{HOST}:{PORT} (proxying /api/* -> {API_BASE}/*)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down frontend server.")
        server.server_close()
