# PolicyLens

A Comparative Study of Keyword-Based, Semantic, and Hybrid Retrieval for Evidence-Grounded Question Answering over Philippine Government Accountability Policies

## Project Description

PolicyLens is a Natural Language Processing (NLP) project that explores different information retrieval approaches for finding relevant provisions in Philippine government accountability policies.

Government accountability documents are distributed across multiple repositories and often use specialized legal terminology. Finding the correct policy provision can be difficult when users phrase questions differently from how the law is written.

This project evaluates three retrieval approaches:

1. BM25 Keyword Retrieval
2. Semantic Retrieval using Sentence-BERT
3. Hybrid Retrieval using Reciprocal Rank Fusion (RRF)

The system retrieves policy provisions that support a user's question and provides evidence-grounded responses with traceable citations.

The study focuses on accountability-related documents obtained from official Philippine government sources, including transparency, anti-corruption, public financial management, auditing, and procurement policies.

# Installation and Setup

```
pip install -r requirements.txt
```