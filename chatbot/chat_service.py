from chatbot.knowledge_base import KnowledgeBase


class ChatService:

    def __init__(self):
        self.knowledge_base = KnowledgeBase()

    def get_response(self, message: str) -> str:
        message = message.lower().strip()

        if "factura" in message or "vence" in message:
            information = self.knowledge_base.load_billing_information()

            if "January 15, 2027" in information:
                return "Tu factura vence el 15 de enero de 2027."

            return "No tengo información sobre el vencimiento de tu factura."

        if "internet" in message or "conexion" in message:
            return "Vamos a revisar tu conexión. ¿Podés reiniciar tu router?"

        if "planes" in message or "paquete" in message:
            return "Tenemos planes de internet y televisión disponibles."

        return "No pude comprender tu consulta. ¿Podés reformularla?"
