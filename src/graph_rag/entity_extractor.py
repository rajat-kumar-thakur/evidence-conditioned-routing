"""Entity and relationship extraction for building knowledge graphs."""

from abc import ABC, abstractmethod
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import re
import hashlib

from src.common.data_loader import Document
from src.common.llm import BaseLLMClient
from src.common.logger import get_logger
from src.graph_rag.knowledge_graph import Entity, Relationship

logger = get_logger(__name__)


@dataclass
class ExtractionResult:
    """Result of entity/relationship extraction from a document."""

    entities: List[Entity]
    relationships: List[Relationship]
    doc_id: str


class EntityExtractor(ABC):
    """Abstract base class for entity extraction."""

    @abstractmethod
    def extract(self, document: Document) -> ExtractionResult:
        """Extract entities and relationships from a document."""
        pass

    def extract_batch(self, documents: List[Document]) -> List[ExtractionResult]:
        """Extract from multiple documents."""
        results = []
        for doc in documents:
            try:
                result = self.extract(doc)
                results.append(result)
            except Exception as e:
                logger.warning(f"Extraction failed for doc {doc.doc_id}: {e}")
        return results


class SpacyExtractor(EntityExtractor):
    """
    Entity extraction using spaCy NER.

    Fast and free, but limited to predefined entity types
    and rule-based relationship extraction.
    """

    # Map spaCy entity types to our types
    ENTITY_TYPE_MAP = {
        "PERSON": "PERSON",
        "ORG": "ORGANIZATION",
        "GPE": "LOCATION",
        "LOC": "LOCATION",
        "FAC": "LOCATION",
        "PRODUCT": "PRODUCT",
        "EVENT": "EVENT",
        "DATE": "DATE",
        "MONEY": "MONEY",
        "PERCENT": "PERCENT",
        "WORK_OF_ART": "WORK",
        "LAW": "LAW",
    }

    def __init__(self, model_name: str = "en_core_web_lg"):
        """
        Initialize spaCy extractor.

        Args:
            model_name: spaCy model to use (download with: python -m spacy download en_core_web_lg)
        """
        import spacy

        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            logger.warning(f"Model {model_name} not found. Downloading...")
            from spacy.cli import download

            download(model_name)
            self.nlp = spacy.load(model_name)

    def extract(self, document: Document) -> ExtractionResult:
        """Extract entities and relationships using spaCy."""
        doc = self.nlp(document.content)

        entities = []
        entity_map = {}  # text -> entity_id for deduplication

        # Extract named entities
        for ent in doc.ents:
            if ent.label_ not in self.ENTITY_TYPE_MAP:
                continue

            # Normalize entity name
            name = ent.text.strip()
            name_key = name.lower()

            if name_key in entity_map:
                # Already seen this entity
                continue

            entity_id = hashlib.md5(f"{name_key}_{ent.label_}".encode()).hexdigest()[:12]
            entity_type = self.ENTITY_TYPE_MAP[ent.label_]

            entity = Entity(
                id=entity_id,
                name=name,
                entity_type=entity_type,
                properties={"spacy_label": ent.label_},
                source_docs=[document.doc_id],
            )
            entities.append(entity)
            entity_map[name_key] = entity_id

        # Extract relationships using dependency parsing
        relationships = self._extract_relationships(doc, entity_map, document.doc_id)

        return ExtractionResult(
            entities=entities,
            relationships=relationships,
            doc_id=document.doc_id,
        )

    def _extract_relationships(
        self,
        doc,
        entity_map: Dict[str, str],
        doc_id: str,
    ) -> List[Relationship]:
        """Extract relationships using dependency patterns."""
        relationships = []

        # Simple co-occurrence based relationships
        # Entities in the same sentence are potentially related
        for sent in doc.sents:
            sent_entities = []
            for ent in sent.ents:
                name_key = ent.text.strip().lower()
                if name_key in entity_map:
                    sent_entities.append(entity_map[name_key])

            # Create relationships between co-occurring entities
            for i, source_id in enumerate(sent_entities):
                for target_id in sent_entities[i + 1 :]:
                    rel = Relationship(
                        source_id=source_id,
                        target_id=target_id,
                        relation_type="RELATED_TO",
                        source_docs=[doc_id],
                    )
                    relationships.append(rel)

        # Look for verb-based relationships
        for token in doc:
            if token.pos_ == "VERB":
                # Find subject and object entities
                subj = None
                obj = None

                for child in token.children:
                    if child.dep_ in ("nsubj", "nsubjpass"):
                        # Check if subject is an entity
                        for ent in doc.ents:
                            if child.i >= ent.start and child.i < ent.end:
                                subj = ent.text.strip().lower()
                                break
                    elif child.dep_ in ("dobj", "pobj", "attr"):
                        for ent in doc.ents:
                            if child.i >= ent.start and child.i < ent.end:
                                obj = ent.text.strip().lower()
                                break

                if subj and obj and subj in entity_map and obj in entity_map:
                    rel = Relationship(
                        source_id=entity_map[subj],
                        target_id=entity_map[obj],
                        relation_type=token.lemma_.upper(),
                        properties={"verb": token.text},
                        source_docs=[doc_id],
                    )
                    relationships.append(rel)

        return relationships


class LLMExtractor(EntityExtractor):
    """
    Entity extraction using LLM.

    More accurate and flexible than rule-based approaches,
    but slower and costs money.
    """

    EXTRACTION_PROMPT = """Extract all entities and their relationships from the following text.

For each entity, identify:
- name: The entity's name
- type: One of [PERSON, ORGANIZATION, LOCATION, PRODUCT, EVENT, CONCEPT, DATE, OTHER]

For each relationship, identify:
- source: Source entity name
- target: Target entity name
- relation: The relationship type (use verb form, e.g., WORKS_FOR, LOCATED_IN, OWNS, SUPPLIES_TO)

Output in JSON format:
{{
  "entities": [
    {{"name": "...", "type": "..."}},
    ...
  ],
  "relationships": [
    {{"source": "...", "target": "...", "relation": "..."}},
    ...
  ]
}}

Text:
{text}

Extract entities and relationships (JSON only, no other text):"""

    def __init__(
        self,
        llm_client: BaseLLMClient,
        max_chunk_size: int = 4000,
    ):
        """
        Initialize LLM extractor.

        Args:
            llm_client: LLM client for extraction
            max_chunk_size: Maximum text size to process at once
        """
        self.llm_client = llm_client
        self.max_chunk_size = max_chunk_size

    def extract(self, document: Document) -> ExtractionResult:
        """Extract entities and relationships using LLM."""
        import json

        text = document.content

        # Chunk if too long
        if len(text) > self.max_chunk_size:
            return self._extract_chunked(document)

        prompt = self.EXTRACTION_PROMPT.format(text=text)

        try:
            response = self.llm_client.generate(
                prompt=prompt,
                temperature=0.0,
                max_tokens=2000,
            )

            # Parse JSON response
            json_match = re.search(r"\{[\s\S]*\}", response.content)
            if not json_match:
                logger.warning(f"No JSON found in LLM response for doc {document.doc_id}")
                return ExtractionResult([], [], document.doc_id)

            data = json.loads(json_match.group())

            # Convert to Entity and Relationship objects
            entities = []
            entity_map = {}

            for ent_data in data.get("entities", []):
                name = ent_data.get("name", "").strip()
                if not name:
                    continue

                entity_id = hashlib.md5(name.lower().encode()).hexdigest()[:12]
                entity = Entity(
                    id=entity_id,
                    name=name,
                    entity_type=ent_data.get("type", "OTHER"),
                    source_docs=[document.doc_id],
                )
                entities.append(entity)
                entity_map[name.lower()] = entity_id

            relationships = []
            for rel_data in data.get("relationships", []):
                source_name = rel_data.get("source", "").strip().lower()
                target_name = rel_data.get("target", "").strip().lower()

                if source_name in entity_map and target_name in entity_map:
                    rel = Relationship(
                        source_id=entity_map[source_name],
                        target_id=entity_map[target_name],
                        relation_type=rel_data.get("relation", "RELATED_TO").upper(),
                        source_docs=[document.doc_id],
                    )
                    relationships.append(rel)

            return ExtractionResult(
                entities=entities,
                relationships=relationships,
                doc_id=document.doc_id,
            )

        except Exception as e:
            logger.error(f"LLM extraction failed for doc {document.doc_id}: {e}")
            return ExtractionResult([], [], document.doc_id)

    def _extract_chunked(self, document: Document) -> ExtractionResult:
        """Extract from long documents by chunking."""
        from src.common.data_loader import TextChunker, Chunk

        chunker = TextChunker(chunk_size=self.max_chunk_size, chunk_overlap=200)
        chunks = chunker.chunk_document(document)

        all_entities = []
        all_relationships = []
        seen_entity_ids = set()

        for chunk in chunks:
            chunk_doc = Document(
                content=chunk.content,
                doc_id=f"{document.doc_id}_{chunk.chunk_id}",
            )
            result = self.extract(chunk_doc)

            # Deduplicate entities
            for entity in result.entities:
                if entity.id not in seen_entity_ids:
                    entity.source_docs = [document.doc_id]
                    all_entities.append(entity)
                    seen_entity_ids.add(entity.id)

            # Update relationship source docs
            for rel in result.relationships:
                rel.source_docs = [document.doc_id]
                all_relationships.append(rel)

        return ExtractionResult(
            entities=all_entities,
            relationships=all_relationships,
            doc_id=document.doc_id,
        )
