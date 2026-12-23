from chatbot.chat_service import ChatService


def test_billing_query():
    chatbot = ChatService()

    response = chatbot.get_response("¿Cuándo vence mi factura?")

    assert response == "Tu factura vence el 15 de enero de 2027."


def test_internet_query():
    chatbot = ChatService()

    response = chatbot.get_response("Tengo problemas con internet")

    assert "reiniciar tu router" in response


def test_plans_query():
    chatbot = ChatService()

    response = chatbot.get_response("Quiero conocer los planes")

    assert "planes de internet" in response


def test_unknown_query():
    chatbot = ChatService()

    response = chatbot.get_response("Quiero comprar una casa")

    assert "No pude comprender tu consulta" in response

def test_billing_without_due_date(monkeypatch):
    chatbot = ChatService()

    monkeypatch.setattr(
        chatbot.knowledge_base,
        "load_billing_information",
        lambda: "No billing due date available."
    )

    response = chatbot.get_response("¿Cuándo vence mi factura?")

    assert response == "No tengo información sobre el vencimiento de tu factura."
