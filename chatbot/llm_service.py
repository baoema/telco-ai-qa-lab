
import os

from dotenv import load_dotenv
from google import genai


class LLMService:
    """
    Service responsible for communicating with Google's Gemini API.
    """

    DEFAULT_MODEL = "gemini-3.5-flash-lite"

    def __init__(self, model: str = DEFAULT_MODEL):
        load_dotenv(override=False)

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is not configured. "
                "Check your .env file."
            )

        self.model = model
        self.client = genai.Client(api_key=api_key)

    def generate_response(self, prompt: str) -> str:
        """
        Sends a prompt to Gemini and returns the generated response.
        """

        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt.strip()
            )

            if not response.text:
                raise RuntimeError(
                    "Gemini returned an empty response."
                )

            return response.text.strip()

        except Exception as error:
            raise RuntimeError(
                f"Gemini API request failed: {error}"
            ) from error
