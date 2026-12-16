"""
Versioned yes/no questions and input builders for decision-model routers.

Every question is a binary predicate (OpenAI ``predicate`` / Gemini ``noul``) whose
answer is the probability that the statement is true. Changing any wording here
must bump ``PROMPT_VERSION`` so cached answers from older wordings are not mixed in.
"""
from dataclasses import dataclass
from typing import List, Sequence, Tuple

PROMPT_VERSION = "v1"


@dataclass(frozen=True)
class Question:
    name: str
    instructions: str


_RETRIEVAL_METHODS = (
    "A question-answering system can gather evidence in one of two ways. "
    "(A) Similarity search returns the ten text passages whose wording is most similar to the question. "
    "(B) Knowledge-graph traversal finds the entities named in the question and follows relations "
    "between entities for up to two hops, collecting the facts attached to the connected entities."
)

# E1: query only. Three wordings of the same routing question (prompt-sensitivity check).
QUERY_QUESTIONS: List[Question] = [
    Question(
        "graph_needed_mechanism",
        _RETRIEVAL_METHODS + " Would method B give better evidence for answering this question than "
        "method A? Answer yes only if the facts needed are unlikely to appear in passages that resemble "
        "the question's wording, for example because an entity the question does not name must be "
        "found first.",
    ),
    Question(
        "graph_needed_bridge",
        "Does answering this question require first identifying an intermediate entity that the "
        "question does not name, and then looking up a second fact about that entity?",
    ),
    Question(
        "graph_needed_direct",
        "Would passages retrieved only by their similarity to this question's wording be insufficient "
        "to answer it, so that following links between entities across several documents is needed?",
    ),
]

# E2: question plus the passages Vector RAG actually retrieved.
EVIDENCE_QUESTIONS: List[Question] = [
    Question(
        "evidence_sufficient",
        "Do the retrieved passages contain every fact needed to answer the question correctly? "
        "Answer yes only if a careful reader could state the correct answer from these passages alone.",
    ),
    Question(
        "graph_needed_evidence",
        "These passages were found by similarity search. Would collecting additional facts by following "
        "links between entities in a knowledge graph be needed to answer the question correctly?",
    ),
]

# E3: few-shot. The labelled examples are in the shared input; the target question is last.
FEWSHOT_QUESTIONS: List[Question] = [
    Question(
        "graph_needed_fewshot",
        _RETRIEVAL_METHODS + " The labelled examples show, for earlier questions, whether method B "
        "produced a better answer than method A in this system. For the final question, labelled "
        "'Question to classify', would method B produce a better answer than method A?",
    ),
]

# E4: diagnostic properties of the query, used as router features.
DIAGNOSTIC_QUESTIONS: List[Question] = [
    Question("d_multi_hop", "Does answering this question require combining at least two separate facts?"),
    Question("d_comparison", "Does the question compare two or more entities, for example asking which "
             "is older or whether both share a property?"),
    Question("d_bridge", "Does the question refer to an entity only indirectly, for example 'the director "
             "of film X', so that this entity must be identified before the answer can be found?"),
    Question("d_two_entities", "Does the question explicitly name two or more distinct named entities?"),
    Question("d_temporal", "Does the question involve dates, years, durations or the order of events?"),
    Question("d_numeric", "Is the expected answer a number, quantity or count?"),
    Question("d_yes_no", "Is this a yes/no question?"),
    Question("d_single_passage", "Could the answer plausibly be found in a single encyclopedia paragraph "
             "about one entity that the question names?"),
    Question("d_relation", "Does the question ask about a relationship between entities, such as family, "
             "membership, authorship or location, rather than an attribute of a single entity?"),
]

_SETS = {
    "query": QUERY_QUESTIONS,
    "evidence": EVIDENCE_QUESTIONS,
    "fewshot": FEWSHOT_QUESTIONS,
    "diagnostics": DIAGNOSTIC_QUESTIONS,
}

CONDITIONS = tuple(_SETS)


def question_set(condition: str) -> List[Question]:
    """Questions asked under one experimental condition."""
    return list(_SETS[condition])


def build_query_input(question: str) -> str:
    return f"Question: {question.strip()}"


def build_evidence_input(question: str, vector_context: str) -> str:
    return (
        f"Question: {question.strip()}\n\n"
        f"Passages retrieved by similarity search:\n{vector_context.strip()}"
    )


def build_fewshot_input(examples: Sequence[Tuple[str, int]], question: str) -> str:
    """Labelled examples first (1 = graph retrieval gave the better answer), target question last."""
    lines = ["Labelled examples:"]
    for i, (q, label) in enumerate(examples, 1):
        outcome = "method B gave the better answer" if label == 1 else "method A was sufficient"
        lines.append(f"{i}. {q.strip()}\n   Outcome: {outcome}")
    lines.append("")
    lines.append(f"Question to classify: {question.strip()}")
    return "\n".join(lines)
