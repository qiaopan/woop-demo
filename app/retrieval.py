"""Find past tickets that are similar to a new one.

With an embedding model: compare meaning (cosine similarity of vectors).
Without one: compare words (TF-IDF), which also keeps the demo working if the embedding call fails.
"""
import math
import re
from collections import Counter

# Below this score we say "nothing similar" instead of drafting. Chosen with app/eval_retrieval.py.
MIN_SCORE = {"embeddings": 0.42, "words": 0.30}
COMMON = set("a an and are as at be but by can do for from had has have how i if in is it its me my not of on or our so "
             "that the there they this to was we were what when with you your".split())


def ticket_text(t):
    return f"{t['subject']}. {t['message']}"


def words(text):
    # a light stem, so "boxes" matches "box" and "skipped" matches "skip"
    return Counter(re.sub(r"(ped|ing|ed|es|s)$", "", w) for w in re.findall(r"[a-z]+", text.lower()) if w not in COMMON)


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) or 1)


class TicketSearch:
    def __init__(self, tickets, embed=lambda texts: None):
        self.embed, self.tickets, self.vectors = embed, [], []
        self.method = "embeddings"
        self.add(tickets)

    def add(self, tickets):
        self.tickets += tickets
        if self.method == "embeddings":
            vectors = self._vectors([ticket_text(t) for t in tickets])
            if vectors:
                self.vectors += vectors
            else:
                self.method = "words"

    def _vectors(self, texts):
        try:
            return self.embed(texts)
        except Exception:
            return None

    def search(self, text, k=3):
        """The k most similar past tickets that pass the minimum score, best first."""
        vector = self._vectors([text]) if self.method == "embeddings" else None
        method = "embeddings" if vector else "words"
        scores = [cosine(vector[0], v) for v in self.vectors] if vector else self._word_scores(text)
        ranked = sorted(zip(scores, self.tickets), key=lambda pair: -pair[0])[:k]
        return method, [{**t, "score": round(s, 2)} for s, t in ranked if s >= MIN_SCORE[method]]

    def _word_scores(self, text):
        docs = [words(ticket_text(t)) for t in self.tickets]
        seen = Counter(w for d in docs for w in d)
        weight = {w: math.log((1 + len(docs)) / (1 + n)) + 1 for w, n in seen.items()}  # rare words count more
        query = words(text)
        q = [query[w] * weight[w] for w in weight]
        return [cosine(q, [d[w] * weight[w] for w in weight]) for d in docs]
