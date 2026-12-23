class ChatService:

    def get_response(self, message: str) -> str:
        message = message.lower().strip()

        if "factura" in message or "vence" in message:
            return "Tu factura vence el 15 de enero de 2027."

        if "internet" in message or "conexion" in message:
            return "Vamos a revisar tu conexión. ¿Podés reiniciar tu router?"

        if "planes" in message or "paquete" in message:
            return "Tenemos planes de internet y televisión disponibles."

        return "No pude comprender tu consulta. ¿Podés reformularla?"
