from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentChunker:

    def __init__(self):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=150,
            chunk_overlap=30,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def split_document(self, text: str) -> list[str]:
        return self.splitter.split_text(text)
