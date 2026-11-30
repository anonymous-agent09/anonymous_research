# An Agentic Retrieval-Augmented Generation Framework for Patent-Driven Knowledge Discovery
PatentQA is an AI-powered multi-agent system that helps users discover knowledge from complex patent documents. It improves on traditional RAG approaches by iteratively refining queries, retrieving relevant information, and evaluating answer quality, producing citation-supported responses across technical domains while making patent knowledge more accessible
 <p align="center">
  <img src="[https://github.com/sofean-mso/PatentQA/blob/main/agentic_patent_rag_archi.png](https://github.com/anonymous-agent09/anonymous_research/blob/main/agentic_patent_rag_archi.png)" width="600"/>
</p>

## Abstract:
Patent documents constitute a valuable source of scientific and technological knowledge, yet extracting relevant information remains challenging due to their complex structure, specialized terminology, and dense technical and legal content. Conventional Retrieval-Augmented Generation (RAG) approaches typically follow a single-pass retrieval pipeline, limiting their effectiveness for complex patent-related questions that require iterative reasoning and evidence synthesis. To address these limitations, this work presents PatentQA, an agentic RAG framework for patent-driven knowledge discovery and question answering. PatentQA employs a modular multi-agent architecture that integrates query reformulation, query routing, adaptive retrieval, reflection-based context evaluation, and iterative query refinement to support evidence-grounded answer generation. A hybrid retrieval infrastructure combines lexical and semantic search at both the document and passage levels, enabling the identification and synthesis of relevant technical information from patent corpora. Through iterative reflection, the system assesses the relevance and sufficiency of retrieved evidence, identifies information gaps, and refines subsequent queries to improve contextual coverage. The framework is evaluated across three technical domains, namely  plasma physics, additive manufacturing, and battery materials. The evaluation incorporates citation grounding, semantic similarity, LLM-as-a-judge assessment, consensus-based correctness assessment, and faithfulness. By combining adaptive retrieval with iterative reasoning and citation-supported response generation, PatentQA offers a flexible approach to navigating patent corpora and extracting meaningful technical insights, demonstrating its potential as a research assistant for patent-driven knowledge discovery.<p align="center">


## Features

- 💬 Empowering scientists and researchers with agentic AI to fully automate knowledge discovery within patents.
- 🧠 Driven by LangGraph agents for advanced research.
- 🔍 Patent search queries dynamically generated with LLMs.
- 🌐 Integrated patent research via Vespa AI platform.
- 🤔 Using reflective reasoning to detect knowledge gaps and improve searches.
- 📄 Generates structured answers complete with citations

<p align="center">
  <img src="[https://github.com/sofean-mso/PatentQA/blob/main/agentic_patent_rag_workflow.png](https://github.com/anonymous-agent09/anonymous_research/blob/main/agentic_patent_rag_workflow.png)" width="700"/>
</p>

## License

This project is licensed under the Apache License 2.0 See the [LICENSE]([https://github.com/sofean-mso/Patent-Deep-Research/blob/main/LICENSE](https://github.com/anonymous-agent09/anonymous_research/blob/main/LICENSE)) file for details. 


