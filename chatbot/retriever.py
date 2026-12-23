import re


class Retriever:

    STOPWORDS = {
        "how", "can", "i", "the", "a", "an", "is",
        "are", "on", "in", "of", "to", "and", "or",
        "what", "when", "where", "do", "does"
    }

    def __init__(self, chunks: list[str]):
        self.chunks = chunks

    def retrieve(self, query: str, top_k: int = 2) -> list[str]:
        query_words = set(re.findall(r"\w+", query.lower()))
        query_words -= self.STOPWORDS

        scored_chunks = []

        for chunk in self.chunks:
            chunk_words = set(re.findall(r"\w+", chunk.lower()))
            chunk_words -= self.STOPWORDS

            score = len(query_words.intersection(chunk_words))

            if score > 0:
                scored_chunks.append((score, chunk))

        scored_chunks.sort(key=lambda item: item[0], reverse=True)

        return [
            chunk for score, chunk in scored_chunks[:top_k]
        ]
