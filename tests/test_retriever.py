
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


def test_retrieve_billing_as_invoice():
    chunks = [
        "The invoice due date is January 15, 2027.",
        "Customers can pay using credit card."
    ]

    retriever = Retriever(chunks)

    results = retriever.retrieve("When is my billing deadline?", top_k=1)

    assert len(results) == 1
    assert "invoice due date" in results[0]


def test_retrieve_payment_as_pay():
    chunks = [
        "Customers can pay using credit card.",
        "Internet connection support is available."
    ]

    retriever = Retriever(chunks)

    results = retriever.retrieve("What payment options are available?", top_k=1)

    assert len(results) == 1
    assert "pay using credit card" in results[0]


def test_retrieve_overdue_as_late():
    chunks = [
        "Late payments may receive a late payment fee.",
        "Customers can pay using credit card."
    ]

    retriever = Retriever(chunks)

    results = retriever.retrieve("What happens with overdue payments?", top_k=1)

    assert len(results) == 1
    assert "Late payments" in results[0]


def test_retrieve_returns_empty_for_invalid_query():
    chunks = [
        "Invoices are due on January 15, 2027."
    ]

    retriever = Retriever(chunks)

    assert retriever.retrieve("") == []
    assert retriever.retrieve("   ") == []


def test_retrieve_returns_empty_for_non_positive_top_k():
    chunks = [
        "Invoices are due on January 15, 2027."
    ]

    retriever = Retriever(chunks)

    assert retriever.retrieve("invoice due", top_k=0) == []
    assert retriever.retrieve("invoice due", top_k=-1) == []
