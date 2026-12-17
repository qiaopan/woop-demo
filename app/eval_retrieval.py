"""Check the ticket search on a small labelled set: python -m app.eval_retrieval"""
import json
from pathlib import Path

from dotenv import load_dotenv

from . import retrieval
from .llm import LLM

ROOT = Path(__file__).parent.parent


def main():
    load_dotenv(ROOT / ".env")
    past = json.loads((ROOT / "data" / "resolved_tickets.json").read_text())
    cases = json.loads((ROOT / "data" / "retrieval_eval.json").read_text())
    known, unknown = [c for c in cases if c["expected"]], [c for c in cases if not c["expected"]]
    for name, embed in (("embeddings", LLM().embed), ("words", lambda texts: None)):
        search = retrieval.TicketSearch(list(past), embed)
        if search.method != name:
            print(f"{name}: not set up")
            continue
        saved, retrieval.MIN_SCORE[name] = retrieval.MIN_SCORE[name], -1  # look at raw scores first
        rows = [(c, search.search(c["message"])[1]) for c in cases]
        retrieval.MIN_SCORE[name] = saved
        first = sum(hits[0]["id"] in c["expected"] for c, hits in rows if c["expected"])
        top3 = sum(any(h["id"] in c["expected"] for h in hits) for c, hits in rows if c["expected"])
        drafted = sum(hits[0]["score"] >= saved for c, hits in rows if c["expected"])
        refused = sum(hits[0]["score"] < saved for c, hits in rows if not c["expected"])
        print(f"\n{name} (minimum score {saved})")
        print(f"  right ticket first:     {first}/{len(known)}")
        print(f"  right ticket in top 3:  {top3}/{len(known)}")
        print(f"  found something:        {drafted}/{len(known)}")
        print(f"  correctly found nothing:{refused:>3}/{len(unknown)}")
        for c, hits in sorted(rows, key=lambda r: r[1][0]["score"]):
            ok = "ok  " if any(h["id"] in c["expected"] for h in hits) else ("none" if not c["expected"] else "MISS")
            print(f"    {hits[0]['score']:.2f} {ok} {hits[0]['id']} {c['message']}")


if __name__ == "__main__":
    main()
