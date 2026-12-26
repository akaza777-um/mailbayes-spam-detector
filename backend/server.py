"""Zero-dependency HTTP API server for MailBayes Naive Bayes Spam Detector."""

from __future__ import annotations

import json
import mimetypes
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from naive_bayes import (
    SAMPLE_EMAILS,
    ModelConfig,
    MultinomialNBNGram,
    compare_ngram_configs,
    dataset_summary,
    load_emails,
    save_email,
    serialize_records,
    stratified_split,
)

ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "emails.csv"
FRONTEND_DIST = ROOT_DIR.parent / "frontend" / "dist"


class AppState:
    def __init__(self) -> None:
        self.records = load_emails(DATA_PATH)
        self.config = ModelConfig()
        self.model = MultinomialNBNGram(self.config)
        self.train_ids: set[int] = set()
        self.retrain(self.config)

    def retrain(self, config: ModelConfig) -> dict:
        self.config = config
        self.records = load_emails(DATA_PATH)
        train, test = stratified_split(
            self.records,
            test_split=config.test_split,
            seed=config.seed,
        )
        self.train_ids = {r.id for r in train}
        self.model = MultinomialNBNGram(config)
        self.model.fit(train)
        return self.model.evaluate(test)


STATE = AppState()


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "MailBayes/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        sys.stdout.write(f"[api] {self.address_string()} - {format % args}\n")
        sys.stdout.flush()

    def _send_cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._send_cors()
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors()
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/api/health":
            return self._send_json({
                "status": "ok",
                "model": "Multinomial Naive Bayes + N-Gram",
                "config": STATE.config.to_dict(),
                "accuracy": STATE.model.metrics.get("accuracy"),
                "datasetSize": len(STATE.records),
            })

        if path == "/api/metrics":
            return self._send_json(STATE.model.metrics)

        if path == "/api/samples":
            return self._send_json({"samples": SAMPLE_EMAILS})

        if path == "/api/compare":
            results = compare_ngram_configs(
                STATE.records,
                alpha=STATE.config.alpha,
                remove_stopwords=STATE.config.remove_stopwords,
                normalize_tokens=STATE.config.normalize_tokens,
                test_split=STATE.config.test_split,
                seed=STATE.config.seed,
            )
            return self._send_json({"results": results})

        if path == "/api/ngrams":
            limit = max(5, min(100, int(qs.get("limit", ["25"])[0])))
            order_raw = qs.get("order", [""])[0]
            order = int(order_raw) if order_raw in ("1", "2", "3") else None
            query = qs.get("q", [""])[0]
            data = STATE.model.top_ngrams(limit=limit, order=order, query=query)
            return self._send_json(data)

        if path == "/api/dataset":
            label_filter = qs.get("label", [""])[0].lower()
            query = qs.get("q", [""])[0].strip().lower()
            rows = serialize_records(STATE.records, STATE.train_ids)
            if label_filter in ("spam", "ham"):
                rows = [r for r in rows if r["label"] == label_filter]
            if query:
                rows = [
                    r for r in rows
                    if query in r["subject"].lower() or query in r["body"].lower()
                ]
            return self._send_json({
                "summary": dataset_summary(STATE.records),
                "rows": rows,
            })

        # Fallback: serve static built frontend if present
        if FRONTEND_DIST.exists():
            rel = "index.html" if path == "/" else path.lstrip("/")
            candidate = (FRONTEND_DIST / rel).resolve()
            if str(candidate).startswith(str(FRONTEND_DIST.resolve())) and candidate.is_file():
                mime, _ = mimetypes.guess_type(str(candidate))
                data = candidate.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", mime or "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            index_file = FRONTEND_DIST / "index.html"
            if index_file.is_file() and not path.startswith("/api/"):
                data = index_file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

        self._send_json({"error": "Not found", "path": path}, status=404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json()
        except Exception as exc:  # noqa: BLE001
            return self._send_json({"error": f"Invalid JSON payload: {exc}"}, status=400)

        if path == "/api/predict":
            subject = str(body.get("subject", "")).strip()
            text = str(body.get("body", "")).strip()
            if not subject and not text:
                return self._send_json({"error": "Provide a subject or email body."}, status=400)
            result = STATE.model.predict(subject, text)
            result["config"] = STATE.config.to_dict()
            return self._send_json(result)

        if path == "/api/batch":
            items = body.get("emails", [])
            if not isinstance(items, list) or not items:
                return self._send_json({"error": "Provide a non-empty 'emails' array."}, status=400)
            results = []
            for idx, item in enumerate(items[:100], start=1):
                subj = str(item.get("subject", "")).strip()
                txt = str(item.get("body", "")).strip()
                if not subj and not txt:
                    continue
                pred = STATE.model.predict(subj, txt)
                results.append({
                    "index": idx,
                    "subject": subj or "(no subject)",
                    "preview": txt[:90],
                    "label": pred["label"],
                    "spamProbability": pred["spamProbability"],
                    "logOdds": pred["logOdds"],
                    "topSignal": (
                        pred["topSpamSignals"][0]["ngram"]
                        if pred["label"] == "spam" and pred["topSpamSignals"]
                        else (pred["topHamSignals"][0]["ngram"] if pred["topHamSignals"] else "—")
                    ),
                })
            return self._send_json({"results": results})

        if path == "/api/train":
            ngram_min = max(1, min(3, int(body.get("ngramMin", STATE.config.ngram_min))))
            ngram_max = max(ngram_min, min(3, int(body.get("ngramMax", STATE.config.ngram_max))))
            alpha = max(0.05, min(5.0, float(body.get("alpha", STATE.config.alpha))))
            remove_sw = bool(body.get("removeStopwords", STATE.config.remove_stopwords))
            norm = bool(body.get("normalizeTokens", STATE.config.normalize_tokens))
            min_df = max(1, min(5, int(body.get("minDf", STATE.config.min_df))))
            test_split = max(0.1, min(0.45, float(body.get("testSplit", STATE.config.test_split))))
            seed = int(body.get("seed", STATE.config.seed))

            cfg = ModelConfig(
                ngram_min=ngram_min,
                ngram_max=ngram_max,
                alpha=alpha,
                remove_stopwords=remove_sw,
                normalize_tokens=norm,
                min_df=min_df,
                test_split=test_split,
                seed=seed,
            )
            metrics = STATE.retrain(cfg)
            return self._send_json(metrics)

        if path == "/api/dataset/add":
            label = str(body.get("label", "")).strip().lower()
            subject = str(body.get("subject", "")).strip()
            text = str(body.get("body", "")).strip()
            if label not in ("spam", "ham"):
                return self._send_json({"error": "Label must be 'spam' or 'ham'."}, status=400)
            if not subject and not text:
                return self._send_json({"error": "Subject or body is required."}, status=400)
            record = save_email(DATA_PATH, label, subject, text)
            metrics = STATE.retrain(STATE.config)
            return self._send_json({
                "added": {
                    "id": record.id,
                    "label": record.label,
                    "subject": record.subject,
                    "body": record.body,
                },
                "metrics": metrics,
                "summary": dataset_summary(STATE.records),
            }, status=201)

        self._send_json({"error": "Not found", "path": path}, status=404)


def main() -> None:
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer((host, port), RequestHandler)
    print(f"MailBayes API listening on http://{host}:{port}")
    print(f"Loaded {len(STATE.records)} emails | Accuracy: {STATE.model.metrics.get('accuracy', 0):.2%}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down MailBayes API...")
        server.server_close()


if __name__ == "__main__":
    main()
