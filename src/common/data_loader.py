"""Data loading and document processing utilities."""

import json
from pathlib import Path
from typing import List, Optional, Iterator, Dict, Any
from dataclasses import dataclass, field
import hashlib

from src.common.logger import get_logger

logger = get_logger(__name__)


@dataclass
class Document:
    """Represents a document with content and metadata."""

    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    doc_id: Optional[str] = None

    def __post_init__(self):
        if self.doc_id is None:
            # Generate a unique ID based on content hash
            self.doc_id = hashlib.md5(self.content.encode()).hexdigest()[:12]


@dataclass
class Chunk:
    """Represents a chunk of a document."""

    content: str
    doc_id: str
    chunk_id: str
    start_char: int
    end_char: int
    metadata: Dict[str, Any] = field(default_factory=dict)


class TextChunker:
    """
    Text chunking utility with multiple strategies.

    Supports:
    - Fixed size chunking with overlap
    - Sentence-based chunking
    - Paragraph-based chunking
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        strategy: str = "fixed",
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = strategy

    def chunk_document(self, document: Document) -> List[Chunk]:
        """Split a document into chunks."""
        if self.strategy == "fixed":
            return self._fixed_chunking(document)
        elif self.strategy == "sentence":
            return self._sentence_chunking(document)
        elif self.strategy == "paragraph":
            return self._paragraph_chunking(document)
        else:
            raise ValueError(f"Unknown chunking strategy: {self.strategy}")

    def _fixed_chunking(self, document: Document) -> List[Chunk]:
        """Fixed size chunking with overlap."""
        chunks = []
        text = document.content
        start = 0

        while start < len(text):
            end = min(start + self.chunk_size, len(text))

            # Try to find a good break point (space, newline)
            if end < len(text):
                for break_char in ["\n\n", "\n", ". ", " "]:
                    break_pos = text.rfind(break_char, start, end)
                    if break_pos > start + self.chunk_size // 2:
                        end = break_pos + len(break_char)
                        break

            chunk_content = text[start:end].strip()
            if chunk_content:
                chunk = Chunk(
                    content=chunk_content,
                    doc_id=document.doc_id,
                    chunk_id=f"{document.doc_id}_{len(chunks)}",
                    start_char=start,
                    end_char=end,
                    metadata={**document.metadata, "chunk_index": len(chunks)},
                )
                chunks.append(chunk)

            start = end - self.chunk_overlap
            if start >= len(text) - self.chunk_overlap:
                break

        return chunks

    def _sentence_chunking(self, document: Document) -> List[Chunk]:
        """Sentence-based chunking."""
        import re

        sentences = re.split(r"(?<=[.!?])\s+", document.content)
        chunks = []
        current_chunk = []
        current_length = 0
        start_char = 0

        for sentence in sentences:
            if current_length + len(sentence) > self.chunk_size and current_chunk:
                chunk_content = " ".join(current_chunk)
                chunks.append(
                    Chunk(
                        content=chunk_content,
                        doc_id=document.doc_id,
                        chunk_id=f"{document.doc_id}_{len(chunks)}",
                        start_char=start_char,
                        end_char=start_char + len(chunk_content),
                        metadata={**document.metadata, "chunk_index": len(chunks)},
                    )
                )
                start_char += len(chunk_content) + 1
                current_chunk = []
                current_length = 0

            current_chunk.append(sentence)
            current_length += len(sentence) + 1

        if current_chunk:
            chunk_content = " ".join(current_chunk)
            chunks.append(
                Chunk(
                    content=chunk_content,
                    doc_id=document.doc_id,
                    chunk_id=f"{document.doc_id}_{len(chunks)}",
                    start_char=start_char,
                    end_char=start_char + len(chunk_content),
                    metadata={**document.metadata, "chunk_index": len(chunks)},
                )
            )

        return chunks

    def _paragraph_chunking(self, document: Document) -> List[Chunk]:
        """Paragraph-based chunking."""
        paragraphs = document.content.split("\n\n")
        chunks = []
        start_char = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                start_char += 2
                continue

            if len(para) > self.chunk_size:
                # Split large paragraphs with fixed chunking
                sub_doc = Document(content=para, metadata=document.metadata)
                sub_chunks = self._fixed_chunking(sub_doc)
                for sub_chunk in sub_chunks:
                    sub_chunk.start_char += start_char
                    sub_chunk.end_char += start_char
                    sub_chunk.chunk_id = f"{document.doc_id}_{len(chunks)}"
                    chunks.append(sub_chunk)
            else:
                chunks.append(
                    Chunk(
                        content=para,
                        doc_id=document.doc_id,
                        chunk_id=f"{document.doc_id}_{len(chunks)}",
                        start_char=start_char,
                        end_char=start_char + len(para),
                        metadata={**document.metadata, "chunk_index": len(chunks)},
                    )
                )

            start_char += len(para) + 2

        return chunks


class DataLoader:
    """
    Data loader for various document formats.

    Supports: .txt, .json, .jsonl, .md
    """

    def __init__(self, data_dir: Optional[Path] = None):
        from src.common.config import get_config

        config = get_config()
        self.data_dir = data_dir or config.raw_data_dir

    def load_document(self, file_path: Path) -> Document:
        """Load a single document from file."""
        file_path = Path(file_path)
        suffix = file_path.suffix.lower()

        if suffix in [".txt", ".md"]:
            content = file_path.read_text(encoding="utf-8")
            return Document(
                content=content,
                metadata={"source": str(file_path), "format": suffix[1:]},
            )
        elif suffix == ".json":
            data = json.loads(file_path.read_text(encoding="utf-8"))
            content = data.get("content", data.get("text", str(data)))
            metadata = {k: v for k, v in data.items() if k not in ["content", "text"]}
            metadata["source"] = str(file_path)
            return Document(content=content, metadata=metadata)
        else:
            raise ValueError(f"Unsupported file format: {suffix}")

    def load_documents(self, pattern: str = "**/*.txt") -> List[Document]:
        """Load multiple documents matching a pattern."""
        documents = []
        for file_path in self.data_dir.glob(pattern):
            try:
                doc = self.load_document(file_path)
                documents.append(doc)
                logger.debug(f"Loaded document: {file_path}")
            except Exception as e:
                logger.warning(f"Failed to load {file_path}: {e}")
        logger.info(f"Loaded {len(documents)} documents")
        return documents

    def load_jsonl(self, file_path: Path) -> Iterator[Document]:
        """Load documents from a JSONL file (streaming)."""
        file_path = Path(file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f):
                try:
                    data = json.loads(line)
                    content = data.get("content", data.get("text", str(data)))
                    metadata = {
                        k: v for k, v in data.items() if k not in ["content", "text"]
                    }
                    metadata["source"] = str(file_path)
                    metadata["line_number"] = line_num
                    yield Document(content=content, metadata=metadata)
                except json.JSONDecodeError as e:
                    logger.warning(f"Failed to parse line {line_num}: {e}")

    def save_processed(self, documents: List[Document], output_path: Path):
        """Save processed documents to JSONL format."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            for doc in documents:
                data = {
                    "doc_id": doc.doc_id,
                    "content": doc.content,
                    "metadata": doc.metadata,
                }
                f.write(json.dumps(data) + "\n")

        logger.info(f"Saved {len(documents)} documents to {output_path}")
