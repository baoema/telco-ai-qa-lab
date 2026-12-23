from pathlib import Path


class KnowledgeBase:

    def __init__(self):
        self.file_path = (
            Path(__file__).resolve().parent.parent
            / "knowledge_base"
            / "billing.md"
        )

    def load_billing_information(self) -> str:
        return self.file_path.read_text(encoding="utf-8")
