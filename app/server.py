"""Small local web server: python -m app.server"""
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dotenv import load_dotenv

from .agent import Agent, Session, review_text
from .inbox import Inbox
from .store import RequestError, Store

ROOT = Path(__file__).parent.parent
load_dotenv(ROOT / ".env")
store = Store()
agent = Agent(store)
inbox = Inbox(store, agent.llm)
sessions, notices = {}, {}
lock = threading.Lock()


def state(sid):
    s = sessions.get(sid)
    return {
        "customer": s.customer["name"] if s and s.customer else None,
        "orders": store.orders_for(s.customer["id"]) if s and s.customer else [],
        "approvals": store.rows("SELECT r.*, c.name FROM requests r JOIN customers c ON c.id=r.customer_id "
                                "WHERE r.status='pending_approval' ORDER BY r.id"),
        "awaiting": bool(store.open_request(sid)),
        "audit": store.rows("SELECT * FROM audit ORDER BY id DESC LIMIT 60"),
        "notices": notices.pop(sid, []),
        "tickets": list(inbox.tickets.values()),
        "past_count": len(inbox.search.tickets),
        "model": agent.llm.name,
        "subscription": store.subscription(s.customer["id"]) if s and s.customer else None,
        "stage": s.saving["stage"] if s and s.saving else None,
    }


class Handler(BaseHTTPRequestHandler):
    def send(self, body, kind="application/json", code=200):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            return self.send((ROOT / "static" / "index.html").read_bytes(), "text/html; charset=utf-8")
        report = ROOT / "reports" / "weekly-feedback.html"
        if self.path == "/report" and report.exists():
            return self.send(report.read_bytes(), "text/html; charset=utf-8")
        self.send({"error": "not found"}, code=404)

    def do_POST(self):
        if "application/json" not in self.headers.get("Content-Type", ""):
            return self.send({"error": "JSON only"}, code=415)
        try:
            body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 20000)))
            sid = str(body["session"])[:64]
        except (ValueError, KeyError, TypeError):
            return self.send({"error": "bad request"}, code=400)
        out = {}
        if self.path == "/api/chat":
            with lock:
                session = sessions.setdefault(sid, Session(sid))
            text = str(body.get("message", "")).strip()[:1000]
            if text:
                out["reply"] = agent.reply(session, text)
        elif self.path == "/api/review":  # demo only: a real system needs staff sign-in here
            try:
                r = store.review_request(int(body["id"]), body.get("approve") is True)
                note = review_text(r)
                notices.setdefault(r["session_id"], []).append(note)
                if r["session_id"] in sessions:
                    sessions[r["session_id"]].history.append({"role": "assistant", "content": note})
            except RequestError as e:
                out["error"] = str(e)
        elif self.path in ("/api/draft", "/api/send"):
            try:
                tid = str(body.get("ticket"))
                inbox.draft(tid) if self.path == "/api/draft" else inbox.send(tid, body.get("reply", ""))
            except RequestError as e:
                out["error"] = str(e)
        elif self.path == "/api/reset":
            store.reset()
            inbox.reset()
            sessions.clear()
            notices.clear()
        elif self.path != "/api/state":
            return self.send({"error": "not found"}, code=404)
        self.send({**out, **state(sid)})

    def log_message(self, *_):
        pass


if __name__ == "__main__":
    port = int(os.getenv("PORT") or 8010)
    print(f"Woop Demo running at http://localhost:{port}  ({agent.llm.name})")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
