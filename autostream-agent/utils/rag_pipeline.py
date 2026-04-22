"""
utils/rag_pipeline.py

Improved RAG pipeline for AutoStream:
- Loads local JSON KB
- Splits into chunks
- Performs keyword-based retrieval (no paid embeddings)
- Returns only relevant context (true RAG behavior)
"""

import json
from pathlib import Path
from typing import List


# ── Path to knowledge base ──────────────────────────────────────────────

KB_PATH = Path(__file__).parent.parent / "knowledge_base" / "autostream_kb.json"


# ── Load KB ─────────────────────────────────────────────────────────────

def load_knowledge_base() -> dict:
    if not KB_PATH.exists():
        raise FileNotFoundError(f"Knowledge base not found at {KB_PATH}")
    
    with open(KB_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ── Convert KB → chunks ─────────────────────────────────────────────────

def build_chunks(kb: dict) -> List[str]:
    """
    Convert structured KB into small searchable text chunks.
    """

    chunks = []

    # Company info
    co = kb.get("company", {})
    chunks.append(f"{co.get('name', '')}: {co.get('description', '')}")

    # Pricing plans
    for plan in kb.get("pricing_plans", []):
        text = f"""
        Plan: {plan['name']}
        Price: ${plan['price_monthly']}/month
        Best for: {plan['best_for']}
        Features: {', '.join(plan['features'])}
        """
        chunks.append(text.strip())

    # Policies
    for policy in kb.get("policies", []):
        chunks.append(f"{policy['policy']}: {policy['details']}")

    # FAQs
    for faq in kb.get("faqs", []):
        chunks.append(f"Q: {faq['question']} A: {faq['answer']}")

    return chunks


# ── Simple keyword search (FREE alternative to embeddings) ──────────────

def keyword_search(query: str, chunks: list, top_k: int = 3) -> list:
    query = query.lower()

    scored = []

    for chunk in chunks:
        text = chunk.lower()
        score = 0

        # basic keyword match
        for word in query.split():
            if word in text:
                score += 2

        # boost for pricing queries
        if any(k in query for k in ["price", "plan", "cost"]):
            if "price" in text or "plan" in text:
                score += 3

        # boost for policy queries
        if any(k in query for k in ["refund", "policy"]):
            if "policy" in text:
                score += 3

        scored.append((score, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)

    return [c for s, c in scored if s > 0][:top_k]


# ── Public RAG function ─────────────────────────────────────────────────

def get_rag_context(query: str) -> str:
    """
    Main function used by agent:
    - Takes user query
    - Returns relevant KB context only
    """

    kb = load_knowledge_base()
    chunks = build_chunks(kb)

    relevant_chunks = keyword_search(query, chunks)

    if not relevant_chunks:
        return "\n\n".join(chunks[:3])

    return "\n\n".join(relevant_chunks)


# ── Debug run ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_query = "pricing and plans"
    print(get_rag_context(test_query))