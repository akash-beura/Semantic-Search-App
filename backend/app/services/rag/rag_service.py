
from uuid import UUID

from sqlalchemy.orm import Session

from app.services.context.context_ordering import OrderingStrategy
from app.services.rag.retrieval_service import retrieve_context
from app.services.rag.prompt_builder import build_rag_messages
from app.services.rag.generation_service import generate_response


INSUFFICIENT_CONTEXT_ANSWER = (
    "I couldn't find sufficient information in the available "
    "documents to answer your question."
)


def generate_rag_answer(
    db: Session,
    question: str,
    top_k: int = 5,
    document_id: UUID | None = None,
    page_number: int | None = None,
    source: str | None = None,
    token_budget: int = 4000,
    temperature: float = 0.2,
    top_p: float = 0.9,
    generation_top_k: int = 40,
    ordering_strategy: OrderingStrategy = "relevance_desc",
    enable_reranking: bool = True,
    reranking_top_n: int = 5
) -> dict[str, object]:

    if not question or not question.strip():
        raise ValueError("Question cannot be empty")

    # Step 1: Retrieve relevant context
    context_result = retrieve_context(
        db=db,
        query=question.strip(),
        top_k=top_k,
        document_id=document_id,
        page_number=page_number,
        source=source,
        token_budget=token_budget,
        ordering_strategy=ordering_strategy,
        enable_reranking=enable_reranking,
        reranking_top_n=reranking_top_n
    )

    # Step 2: Check whether usable context exists
    if not context_result.context.strip():
        return {
            "answer": INSUFFICIENT_CONTEXT_ANSWER,
            "sources": context_result.sources,
            "stats": context_result.stats,
            "generation_skipped": True,
        }

    # Step 3: Build the LLM prompt
    messages = build_rag_messages(
        question=question,
        context_result=context_result,
    )

    # Step 4: Generate the answer
    answer = generate_response(
        messages=messages,
        temperature=temperature,
        top_p=top_p,
        top_k=generation_top_k,
    )
    # Step 5: Return answer and retrieval metadata
    return {
        "answer": answer,
        "sources": context_result.sources,
        "stats": context_result.stats,
        "generation_skipped": False,
    }
