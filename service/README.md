# sanad service

FastAPI service behind سند: retrieval, LLM reranking, a two-round retrieval agent, and grounded answers with article citations.

    GEMINI_API_KEY=... uvicorn app:app --port 8000

POST /api/ask {"q": "كم مدة رئاسة رئيس الجمهورية"}
