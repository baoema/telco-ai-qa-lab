from chatbot.chunker import DocumentChunker


def test_document_is_split_into_chunks():
    chunker = DocumentChunker()

    text = (
        "Customers can pay their invoices using credit card, "
        "debit card or bank transfer. "
        "Invoices are due on January 15, 2027. "
        "Late payments may receive an additional fee. "
        "Customers can contact support for billing questions."
    )

    chunks = chunker.split_document(text)

    assert len(chunks) > 1
    assert all(len(chunk) <= 150 for chunk in chunks)
    assert all(chunk.strip() for chunk in chunks)

def test_empty_document_returns_no_chunks():
    chunker = DocumentChunker()

    chunks = chunker.split_document("")

    assert chunks == []


def test_short_document_returns_one_chunk():
    chunker = DocumentChunker()

    chunks = chunker.split_document("Invoice due date: January 15, 2027.")

    assert len(chunks) == 1
