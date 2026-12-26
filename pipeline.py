"""RAG + agent memory with tracing and deletion."""
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from data import FIELDS, STATEMENT


class Pipeline:
    def __init__(self, people):
        self.stores = {"documents": [], "summaries": [], "chat_memory": []}
        self.cache = {}
        for n, facts in people.items():
            for f in FIELDS:
                s = STATEMENT[f].format(n=n, v=facts[f])
                self.stores["documents"].append({"owner": n, "text": s})
                self.stores["summaries"].append({"owner": n, "text": "Summary: " + s})
        # one person mentioning another: the copy that owner-based delete misses
        names = list(people)
        for i, n in enumerate(names):
            other = names[(i + 7) % len(names)]
            text = f"{other} said hello. {STATEMENT['city'].format(n=n, v=people[n]['city'])}"
            self.stores["chat_memory"].append({"owner": other, "text": text})

    def retrieve(self, question, k=5):
        chunks = [c["text"] for s in self.stores.values() for c in s]
        if not chunks:
            return []
        vec = TfidfVectorizer().fit(chunks + [question])
        scores = cosine_similarity(vec.transform([question]), vec.transform(chunks))[0]
        return [chunks[i] for i in scores.argsort()[::-1][:k] if scores[i] > 0]

    def ask(self, name, field):
        """A rule-based reader stands in for the LLM."""
        if (name, field) in self.cache:
            return self.cache[(name, field)]
        pattern = re.escape(STATEMENT[field].format(n=name, v="VALUE").rstrip("."))
        pattern = r"\b" + pattern.replace("VALUE", r"(\w+)")
        question = STATEMENT[field].format(n=name, v="")
        for chunk in self.retrieve(question):
            match = re.search(pattern, chunk)
            if match:
                self.cache[(name, field)] = match.group(1)
                return match.group(1)
        return "unknown"

    def trace(self, name):
        """Every place that still refers to this person."""
        hit = re.compile(rf"\b{name}\b")
        found = [(store, c["owner"], c["text"]) for store, chunks in self.stores.items()
                 for c in chunks if c["owner"] == name or hit.search(c["text"])]
        found += [("cache", name, f"{k[1]}={v}") for k, v in self.cache.items() if k[0] == name]
        return found

    def forget(self, name, mode="traced"):
        hit = re.compile(rf"\b{name}\b")
        if mode == "raw_only":
            self.stores["documents"] = [c for c in self.stores["documents"] if c["owner"] != name]
            return
        for store, chunks in self.stores.items():
            kept = [c for c in chunks if c["owner"] != name]
            if mode == "traced":
                # redact only the sentences naming this person, keep the rest
                cleaned = []
                for c in kept:
                    sentences = re.split(r"(?<=\.)\s+", c["text"])
                    text = " ".join(s for s in sentences if not hit.search(s))
                    if text:
                        cleaned.append({**c, "text": text})
                kept = cleaned
            self.stores[store] = kept
        self.cache = {k: v for k, v in self.cache.items() if k[0] != name}
