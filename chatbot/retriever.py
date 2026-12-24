
import re


class Retriever:

    STOPWORDS = {
        "how", "can", "i", "the", "a", "an", "is",
        "are", "on", "in", "of", "to", "and", "or",
        "what", "when", "where", "do", "does", "my",
        "your", "me", "please", "for", "with", "this",
        "that", "it", "be", "have", "has"
    }

    SYNONYMS = {
        "invoices": "invoice",
        "billing": "invoice",
        "bill": "invoice",
        "bills": "invoice",

        "deadlines": "due",
        "deadline": "due",
        "overdue": "late",

        "payments": "payment",
        "pay": "payment",
        "paying": "payment",
        "paid": "payment",

        "methods": "method",
        "options": "method",

        "cards": "card",
        "transfers": "transfer",

        "customers": "customer",
        "accounts": "account"
    }

    def __init__(self, chunks: list[str]):
        self.chunks = chunks

    def _normalize_words(self, text: str) -> set[str]:
        words = re.findall(r"\b\w+\b", text.lower())

        normalized_words = set()

        for word in words:
            if word in self.STOPWORDS:
                continue

            normalized_word = self.SYNONYMS.get(word, word)
            normalized_words.add(normalized_word)

        return normalized_words

    def retrieve(self, query: str, top_k: int = 2) -> list[str]:

        if not query or not query.strip() or top_k <= 0:
            return []

        query_words = self._normalize_words(query)

        scored_chunks = []

        for chunk in self.chunks:
            chunk_words = self._normalize_words(chunk)

            score = len(query_words.intersection(chunk_words))

            if score > 0:
                scored_chunks.append((score, chunk))

        scored_chunks.sort(
            key=lambda item: item[0],
            reverse=True
        )

        return [
            chunk for score, chunk in scored_chunks[:top_k]
        ]
