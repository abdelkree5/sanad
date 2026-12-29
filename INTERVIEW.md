# How to talk about this in an interview

**What it is.** A question-answering system over the Egyptian constitution. You ask in Arabic, it finds
the right articles and writes a short answer with the article number cited. If the constitution does not
cover the question, it says so instead of making something up.

**The decision I own.** Plain keyword search put the wrong article first about a quarter of the time, so I
added an LLM reranking step and built a 30-question test set to measure it: recall of the right article in
the top five went to 90 percent, and every answer is generated only from the retrieved articles.

**Built with AI coding tools**, and I can walk through each stage: the parsing of the 247 articles, the
Arabic normalization, BM25, the reranker prompt, the grounding rule, and the tests.
