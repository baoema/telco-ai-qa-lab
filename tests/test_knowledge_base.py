from chatbot.knowledge_base import KnowledgeBase


def test_load_billing_information():
    knowledge_base = KnowledgeBase()

    content = knowledge_base.load_billing_information()

    assert content != ""
    assert "January 15, 2027" in content
    assert "Credit card" in content
    assert "Bank transfer" in content
