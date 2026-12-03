
from langchain_openai import ChatOpenAI
import os

# Paste the entire Retrieval System code cell here.

import re
import math
from collections import Counter
from functools import lru_cache

# Hybrid retrieval configuration
KEYWORD_WEIGHT = 0.80
CANDIDATE_K = 20
RRF_CONSTANT = 10


# Convert text into searchable keywords
STOP_WORDS = {
    "a", "an", "the", "is", "are", "was",
    "were", "be", "been", "being",
    "in", "on", "at", "to", "for",
    "of", "with", "and", "or",
    "i", "my", "me", "you", "your",
    "it", "its", "this", "that",
    "do", "does", "did", "can", "could",
    "would", "should", "will",
    "what", "when", "where", "how",
    "who", "which", "there"
}


def keyword_tokens(text):

    aliases = {
        "florida": "fl",
        "georgia": "ga",
        "illinois": "il",
        "colorado": "co",
        "massachusetts": "ma",
        "washington": "wa",
        "pets": "pet",
        "charges": "charge",
        "fees": "fee",
        "dogs": "dog",
        "rooms": "room",
        "guests": "guest",
        "reservations": "reservation"
    }

    tokens = re.findall(
        r"[a-z0-9]+",
        text.lower()
    )

    return [
        aliases.get(token, token)
        for token in tokens
        if token not in STOP_WORDS
    ]


# Build and cache the BM25 keyword index
@lru_cache(maxsize=2)
def build_keyword_index(vectorstore):

    ids = list(vectorstore.index_to_docstore_id.values())

    documents = [
        vectorstore.docstore.search(doc_id)
        for doc_id in ids
    ]

    counts = [
        Counter(keyword_tokens(doc.page_content))
        for doc in documents
    ]

    lengths = [
        sum(count.values())
        for count in counts
    ]

    avg_length = sum(lengths) / max(len(lengths), 1) or 1.0

    df = Counter(
        term
        for count in counts
        for term in count
    )

    idf = {
        term: math.log(
            1 + (len(documents) - freq + 0.5)
            / (freq + 0.5)
        )
        for term, freq in df.items()
    }

    return documents, counts, lengths, avg_length, idf


# Combine keyword and semantic retrieval
def hybrid_search(query, k=4, vectorstore=None):

    if vectorstore is None:
        raise ValueError("A vectorstore is required")

    if k < 1 or not query.strip():
        return []

    documents, counts, lengths, avg_length, idf = (
        build_keyword_index(vectorstore)
    )

    if not documents:
        return []

    pool = min(max(CANDIDATE_K, k), len(documents))
    terms = set(keyword_tokens(query))

    # Calculate BM25 keyword relevance scores
    scores = []

    for i, count in enumerate(counts):

        norm = 1.5 * (
            0.25 + 0.75 * lengths[i] / avg_length
        )

        score = sum(
            idf.get(term, 0.0) * count[term] * 2.5
            / (count[term] + norm)
            for term in terms
            if count[term]
        )

        scores.append((score, i))

    # Keyword search results
    lexical = [
        documents[i]
        for score, i in sorted(
            scores, reverse=True
        )[:pool]
        if score > 0
    ]

    # FAISS semantic search results
    semantic = vectorstore.similarity_search(
        query, k=pool
    )

    # Combine both rankings using weighted RRF
    fused = {}
    by_key = {}

    for hits, weight in (
        (lexical, KEYWORD_WEIGHT),
        (semantic, 1 - KEYWORD_WEIGHT)
    ):

        seen = set()

        for rank, doc in enumerate(hits, 1):

            key = " ".join(doc.page_content.split())

            if key in seen:
                continue

            seen.add(key)
            by_key.setdefault(key, doc)

            fused[key] = fused.get(key, 0.0) + (
                weight / (RRF_CONSTANT + rank)
            )

    # Rank combined results
    ranked = sorted(
        fused, key=fused.get, reverse=True
    )

    return [
        by_key[key]
        for key in ranked[:k]
    ]


# Return the final retrieved chunks
def retrieve(query: str, k: int = 2,
             vectorstore=None) -> list[str]:

    if k <= 0:
        return []

    results = hybrid_search(
        query,
        k=vectorstore.index.ntotal,
        vectorstore=vectorstore
    )

    retrieved_chunks = []
    seen_parents = set()

    for doc in results:

        parent_id = doc.metadata["parent_id"]

        if parent_id in seen_parents:
            continue

        seen_parents.add(parent_id)

        content = doc.metadata["parent_content"]

        metadata = {
            "source": doc.metadata["source"],
            "section": doc.metadata["section"]
        }

        retrieved_chunks.append(
            f"Content:\n\n{content}\n\n"
            f"Metadata:\n{metadata}"
        )

        if len(retrieved_chunks) == k:
            break

    return retrieved_chunks

# Paste the generate() function here.
# Define the generation function that prompts the LLM with the retrieved context
def generate(query, retrieved_chunks, model) -> str:

    rules = """
    1. Use only information explicitly supported by the retrieved AuroraStay Hotels policy documents.

    2. Do not use outside knowledge, assumptions, or information not present in the retrieved policy information.

    3. Include all relevant information needed to answer the user's query completely, combining information from multiple retrieved documents when necessary.

    4. Do not omit important conditions, restrictions, limitations, exceptions, eligibility requirements, fees, deadlines, or approval requirements.

    5. When answering property-specific questions, use only information applicable to the requested property. Do not apply another property's policies, prices, amenities, or restrictions.

    6. When answering reservation, cancellation, modification, or refund questions, distinguish between applicable rate plans, booking channels, and property-specific rules. Include any required verification or approval procedures.

    7. Answer the user's specific question directly. Include only relevant policy information and any necessary verification, operational instructions, or escalation procedures.

    8. Keep the answer concise, clear, professional, and easy for hotel staff to understand and communicate to guests.

    9. Do not invent prices, fees, refund amounts, cancellation deadlines, occupancy limits, amenities, check-in or check-out times, accessibility accommodations, or policy exceptions.

    10. If the retrieved information is insufficient to answer the question, say:
        "The available policy documents do not contain enough information to answer this question."

        If only part of the question can be answered, provide the supported information and clearly identify what is missing.

        If the retrieved information conflicts, apply any explicitly documented policy precedence rules. If the conflict cannot be resolved, clearly identify the conflict and recommend the appropriate verification or escalation procedure supported by the retrieved documents.

    """  # Enter your own rules for how the LLM should generate the answer

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    {rules}

    Answer:
    """

    return model.invoke(prompt)

# Paste the rag() function here.
# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
