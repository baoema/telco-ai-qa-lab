from chatbot.retriever import Retriever


def test_retrieve_most_relevant_chunk():
    chunks = [
        "Invoices are due on January 15, 2027.",
        "Customers can pay using credit card or bank transfer.",
        "Internet connection support is available."
    ]

    retriever = Retriever(chunks)

    results = retriever.retrieve("When are invoices due?", top_k=1)

    assert len(results) == 1
    assert "Invoices are due" in results[0]


def test_retrieve_without_matches():
    chunks = [
        "Invoices are due on January 15, 2027.",
        "Customers can pay using credit card."
    ]

    retriever = Retriever(chunks)

    results = retriever.retrieve("How can I watch television?", top_k=2)

    assert results == []


def test_retrieve_respects_top_k():
    chunks = [
        "Invoice payment with credit card.",
        "Invoice payment with debit card.",
        "Invoice payment with bank transfer."
    ]

    retriever = Retriever(chunks)

    results = retriever.retrieve("Invoice payment", top_k=2)

    assert len(results) == 2
