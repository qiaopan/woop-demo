"""Small web server: python -m app.server. Every page load gets its own copy of the mock data."""
import json
import os
import threading
import time
from collections import Counter, OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dotenv import load_dotenv

from .agent import Agent, Session, review_text
from .inbox import Inbox
from .llm import LLM
from .store import RequestError, Store

ROOT = Path(__file__).parent.parent
load_dotenv(ROOT / ".env")
llm = LLM()
base = Inbox(Store(), llm).base  # past tickets, embedded once at start-up
lock = threading.Lock()
MAX_SPACES = 100  # the page that has been idle longest is dropped first


class Space:
    """One visitor's demo: mock orders, inbox and chats that nobody else can see or change."""

    def __init__(self):
        self.store = Store()
        self.agent = Agent(self.store, llm)
        self.inbox = Inbox(self.store, llm, base)
        self.sessions, self.notices = {}, {}


spaces = OrderedDict()


def space(key, new=False):
    with lock:
        if new:
            spaces.pop(key, None)
        if key not in spaces:
            spaces[key] = Space()
        spaces.move_to_end(key)
        while len(spaces) > MAX_SPACES:
            spaces.popitem(last=False)
        return spaces[key]


class Budget:
    """Daily cap on requests that use the model, for everyone together and for each address. 0 means no cap."""

    def __init__(self, total, each):
        self.total, self.each, self.day, self.used = total, each, None, Counter()

    def take(self, who):
        with lock:
            today = time.strftime("%Y-%m-%d")
            if today != self.day:
                self.day, self.used = today, Counter()
            if (self.total and self.used.total() >= self.total) or (self.each and self.used[who] >= self.each):
                return False
            self.used[who] += 1
            return True


budget = Budget(int(os.getenv("DAILY_AI_REQUESTS") or 0), int(os.getenv("DAILY_AI_REQUESTS_PER_VISITOR") or 0))
LIMIT_TEXT = "This demo has reached its AI limit for today. Please try again tomorrow."


def state(sp, sid):
    store, sessions, inbox = sp.store, sp.sessions, sp.inbox
    s = sessions.get(sid)
    return {
        "customer": s.customer["name"] if s and s.customer else None,
        "orders": store.orders_for(s.customer["id"]) if s and s.customer else [],
        "approvals": store.rows("SELECT r.*, c.name FROM requests r JOIN customers c ON c.id=r.customer_id "
                                "WHERE r.status='pending_approval' ORDER BY r.id"),
        "awaiting": bool(store.open_request(sid)),
        "audit": store.rows("SELECT * FROM audit ORDER BY id DESC LIMIT 60"),
        "notices": sp.notices.pop(sid, []),
        "tickets": list(inbox.tickets.values()),
        "past_count": len(inbox.search.tickets),
        "model": llm.name,
        "subscription": store.subscription(s.customer["id"]) if s and s.customer else None,
        "stage": s.saving["stage"] if s and s.saving else None,
    }


class Handler(BaseHTTPRequestHandler):
    def send(self, body, kind="application/json", code=200):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Robots-Tag", "noindex")
        self.send_header("X-Content-Type-Options", "nosniff")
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
            key = str(body.get("demo") or sid)[:64]
        except (ValueError, KeyError, TypeError):
            return self.send({"error": "bad request"}, code=400)
        out = {}
        sp = space(key, new=self.path == "/api/reset")
        store, agent, inbox, sessions, notices = sp.store, sp.agent, sp.inbox, sp.sessions, sp.notices
        # Azure adds the caller's address to the end of X-Forwarded-For, so the last part can't be faked.
        who = self.headers.get("X-Forwarded-For", "local").split(",")[-1].strip().rsplit(":", 1)[0]
        if self.path in ("/api/chat", "/api/draft") and not budget.take(who):
            out["reply" if self.path == "/api/chat" else "error"] = LIMIT_TEXT
        elif self.path == "/api/chat":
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
        elif self.path not in ("/api/state", "/api/reset"):  # a reset already got a new space above
            return self.send({"error": "not found"}, code=404)
        self.send({**out, **state(sp, sid)})

    def log_message(self, *_):
        pass


if __name__ == "__main__":
    port = int(os.getenv("PORT") or 8010)
    print(f"Woop Demo running at http://localhost:{port}  ({llm.name})")
    ThreadingHTTPServer((os.getenv("HOST") or "127.0.0.1", port), Handler).serve_forever()
