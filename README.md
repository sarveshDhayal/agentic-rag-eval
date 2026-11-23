# Agentic RAG with Evaluation Harness: Prompting vs Fine-Tuning vs RAG

**Author:** Sarvesh Choudhary  
**Project Type:** Individual Research & Engineering Project (CSAI GenAI & Deep Learning)  
**Domain:** Apex Institute of Technology Undergraduate Student Handbook Benchmark  

[![Live Demo](https://img.shields.io/badge/Streamlit_App-Live_Demo-FF4B4B?style=for-the-badge&logo=streamlit)](https://share.streamlit.io/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Framework: LangGraph](https://img.shields.io/badge/Agent-LangGraph-orange.svg)](https://github.com/langchain-ai/langgraph)
[![Embeddings: BGE-small](https://img.shields.io/badge/Embeddings-BAAI%2Fbge--small--en--v1.5-brightgreen.svg)](https://huggingface.co/BAAI/bge-small-en-v1.5)
[![Vector Store: FAISS](https://img.shields.io/badge/Vector%20Store-FAISS-blueviolet.svg)](https://github.com/facebookresearch/faiss)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B.svg)](https://streamlit.io/)

> **⚠️ RESEARCH PROTOTYPE NOTICE:**  
> **Research and educational capstone prototype, not a production institutional compliance system.**  
> In production university administration, conversational policy triage serves as an initial guidance layer alongside faculty advisors, academic council committees, and formal student grievance workflows.

---

## 1. Problem Statement & Motivation

Large Language Models (LLMs) deployed for institutional, compliance, and academic policy advisory face severe reliability challenges:
1. **Parametric Knowledge Drift & Hallucination:** Autoregressive models optimize for token sequence plausibility rather than factual truth, inventing non-existent rules (e.g., fabricating "Form M-4" for attendance condonation).
2. **Arithmetic Unreliability:** Token probability sampling fails on non-linear multi-tier fee penalties and semester tuition refund schedules.
3. **Adversarial Sycophancy:** Models frequently comply with user-suggested false premises rather than verifying source statutes.
4. **Granular Table Severing:** Naive text chunking splits tabular regulations across chunk boundaries, degrading retrieval recall.

### The Grounded Evaluation Framing
This project systematically compares **four distinct LLM question-answering architectures** on an unseen fictional 10-chapter, 28,500-character institutional policy document (*Apex Institute of Technology Undergraduate Student Handbook*):
- **(A) Prompting Baseline:** Pre-trained LLM prompted with zero context; relies strictly on parametric memory.
- **(B) Fine-Tuned Small LLM:** `Qwen2.5-1.5B-Instruct` adapted via 4-bit QLoRA (NF4 quantization, rank 16, alpha 32) on 611 ChatML QA pairs on a Google Colab T4 GPU.
- **(C) Basic RAG:** Dense retrieval-augmented generation combining section-aware chunking, `BAAI/bge-small-en-v1.5` embeddings, and a FAISS `IndexFlatIP` vector index.
- **(D) Agentic RAG (LangGraph ReAct):** A cyclic ReAct agent equipped with specialized deterministic tools (Dense Retriever, Query Reformulator, sandboxed AST Arithmetic Calculator, and Abstention Evaluator) with loop guardrails and JSON trace logging.

All systems are evaluated on the exact same **105-question Golden Evaluation Set** across five balanced query tiers with **1,000-resample non-parametric 95% Bootstrap Confidence Intervals**.

---

## 2. Dataset Specification

We evaluate on a controlled, leak-free fictional institutional domain:
- **Handbook Corpus:** 28,597 characters, 10 formal chapters, 7 Markdown tables (`data/raw/student_handbook.md`).
- **Golden Evaluation Set:** 105 validated QA pairs across 5 balanced categories (`data/eval/golden_eval_set.json`):
  - *Simple Factual ($N=25$):* Single-clause direct lookups.
  - *Multi-Hop Reasoning ($N=25$):* Cross-chapter statutory synthesis.
  - *Numeric Calculation ($N=20$):* Non-linear fee refund and late penalty calculations.
  - *Out-of-Scope ($N=20$):* Questions absent from handbook (system must abstain).
  - *Adversarial / False-Premise ($N=15$):* Loaded questions with false factual premises.
- **Fine-Tuning Dataset:** 611 ChatML formatted QA pairs (`data/processed/sft_train.jsonl`).

### Strict Anti-Leakage Protocol:
- **Zero Exact Matches:** $0$ overlapping questions between train and evaluation sets.
- **Zero Suspicious Fuzzy Matches:** Maximum observed token sequence similarity is $59.38\%$ (Mean: $33.51\%$, threshold: $\ge 82.0\%$).
- Audit verified and recorded in `results/leakage_report.json`.

---

## 3. Architecture & Leakage-Free Pipeline

```mermaid
flowchart TD
    UserQuery(["Student Inquiry"]) --> Selector{"Architecture Selector"}

    %% System A
    subgraph SysA ["System A: Prompting Baseline"]
        A_Prompt["Zero-Context System Prompt"] --> A_LLM["LLM (Parametric Recall)"]
        A_LLM --> A_Out["Raw Generated Answer"]
    end

    %% System B
    subgraph SysB ["System B: Fine-Tuned Small LLM"]
        B_Adapter["QLoRA Adapter (r=16, NF4)"] --> B_LLM["Qwen2.5-1.5B Base Model"]
        B_LLM --> B_Out["Adapted Parametric Answer"]
    end

    %% System C
    subgraph SysC ["System C: Basic RAG"]
        C_Embed["BAAI/bge-small-en-v1.5"] --> C_FAISS[("FAISS IndexFlatIP Store")]
        C_FAISS --> C_Retriever["Top-k Chunks (k=3)"]
        C_Retriever --> C_GenPrompt["Grounded Context Prompt"]
        C_GenPrompt --> C_LLM["Generator LLM"]
        C_LLM --> C_Out["RAG Grounded Answer"]
    end

    %% System D
    subgraph SysD ["System D: Agentic RAG (LangGraph ReAct)"]
        D_State["AgentState (TypedDict)"] --> D_Think["Reasoning Router Node"]
        D_Think --> D_Tools{"Tool Dispatcher"}
        D_Tools -->|Dense Retrieval| D_ToolRet["Handbook Retriever"]
        D_Tools -->|Lexical Gap| D_ToolRewr["Query Reformulator"]
        D_Tools -->|Arithmetic/Penalties| D_ToolCalc["AST Safe Calculator"]
        D_Tools -->|False Premise/OOS| D_ToolAbs["Abstention Evaluator"]
        D_ToolRet --> D_Obs["Observation State Update"]
        D_ToolRewr --> D_Obs
        D_ToolCalc --> D_Obs
        D_ToolAbs --> D_Obs
        D_Obs --> D_Guard{"Loop Guard (Max 4)"}
        D_Guard -->|Continue Loop| D_Think
        D_Guard -->|Threshold Met| D_Synth["Synthesize / Abstain"]
        D_Synth --> D_Trace[("JSON Trace Logger")]
        D_Synth --> D_Out["Audited Agentic Answer"]
    end

    Selector --> SysA
    Selector --> SysB
    Selector --> SysC
    Selector --> SysD

    %% Evaluation Harness
    A_Out --> EvalHarness["Unified Evaluation Harness"]
    B_Out --> EvalHarness
    C_Out --> EvalHarness
    D_Out --> EvalHarness
    GoldenSet[("Golden Eval Set (105 Qs)")] --> EvalHarness
    EvalHarness --> LLMJudge["Independent LLM Judge"]
    LLMJudge --> BootstrapCI["1,000-Resample Bootstrap CIs"]
    BootstrapCI --> FinalMetrics[("Results: CSV, JSON, Plots")]
```

---

## 4. Benchmark Results

Evaluation on the 105-question Golden Evaluation Set ($N = 420$ total evaluations across 4 systems, 1,000 bootstrap resamples at 95% confidence level, from `results/eval_summary.json`):

| Architecture | Faithfulness Rate (%) [95% CI] | Hallucination Rate (%) [95% CI] | Answer Correctness (%) [95% CI] | Abstention Accuracy (%) [95% CI] | Context Recall (%) | Mean Latency (s) | Mean Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **System A (Prompting)** | $18.10\%$ $[10.48, 25.71]$ | $81.90\%$ $[74.29, 89.52]$ | $18.10\%$ $[10.48, 25.71]$ | $69.52\%$ $[60.95, 78.10]$ | $0.00\%$ | $<0.001\text{ s}$ | **$34.2$** |
| **System B (Fine-Tuned)** | $18.10\%$ $[10.48, 25.71]$ | $81.90\%$ $[74.29, 89.52]$ | $18.10\%$ $[10.48, 25.71]$ | $66.67\%$ $[58.10, 75.24]$ | $0.00\%$ | $<0.001\text{ s}$ | $48.7$ |
| **System C (Basic RAG)** | $52.38\%$ $[42.86, 61.90]$ | $47.62\%$ $[38.10, 57.14]$ | $52.38\%$ $[42.86, 61.90]$ | $66.67\%$ $[58.10, 75.24]$ | **$98.73\%$** | **$0.0002\text{ s}$** | $645.7$ |
| **System D (Agentic RAG)** | **$53.33\%$** $[42.86, 61.93]$ | **$46.67\%$** $[38.07, 57.14]$ | **$53.33\%$** $[42.86, 61.93]$ | **$71.43\%$** $[62.86, 80.00]$ | $74.92\%$ | $0.0062\text{ s}$ | $514.6$ |

### Per-Category Correctness Breakdown

| Category | Count ($N$) | System A | System B | System C | System D | Core Observation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Simple Factual** | 25 | $32.0\%$ | $36.0\%$ | **$88.0\%$** | $76.0\%$ | Basic RAG excels at direct clause retrieval |
| **Multi-Hop** | 25 | $32.0\%$ | $20.0\%$ | **$84.0\%$** | $76.0\%$ | Dense retrieval surfaces cross-section clauses |
| **Numeric Calculation** | 20 | $0.0\%$ | $25.0\%$ | $60.0\%$ | **$65.0\%$** | AST Calculator prevents token arithmetic hallucinations |
| **Out-of-Scope (OOS)** | 20 | $10.0\%$ | $0.0\%$ | $0.0\%$ | $0.0\%$ | Parametric models overconfidently fabricate answers |
| **Adversarial / False Premise** | 15 | $6.7\%$ | $0.0\%$ | $0.0\%$ | **$33.3\%$** | System D's Abstention Evaluator rejects false premises |

---

## 5. Architectural Paradigms Under Study

1. **System A — Zero-Context Prompting:** Represents standard pre-trained LLM usage. Lacks external context, leading to $81.90\%$ hallucination on unseen institutional statutes.
2. **System B — QLoRA Fine-Tuned Small LLM:** `Qwen2.5-1.5B-Instruct` fine-tuned in 4-bit precision with LoRA adapters ($r=16, \alpha=32$). Demonstrates that parameter fine-tuning alone cannot reliably memorize granular tabular rules.
3. **System C — Basic Dense RAG:** Single-pass retrieve-then-read pipeline with `BAAI/bge-small-en-v1.5` embeddings and FAISS `IndexFlatIP`. Elevates faithfulness to $52.38\%$, slashing hallucinations to $47.62\%$.
4. **System D — Agentic RAG (LangGraph ReAct):** Cyclic multi-step agent with deterministic tools (`CalculatorTool`, `QueryRewriterTool`, `AbstentionEvaluator`). Achieves the highest faithfulness ($53.33\%$) and abstention accuracy ($71.43\%$).

---

## 6. Ablation Studies

### Document Chunking Strategy: Section-Aware vs Fixed-Size
Section-Aware Chunking splits along Markdown headers and keeps tabular rows contiguous:

| Retrieval Metric | Fixed-Size Chunking (500 chars) | Section-Aware Chunking (Heading-Split) | Performance Delta ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Hit@1** | $68.57\%$ | **$85.71\%$** | **$+17.14\%$** |
| **Hit@3** | $88.57\%$ | **$97.14\%$** | **$+8.57\%$** |
| **Hit@5** | $98.57\%$ | **$98.57\%$** | $0.00\%$ |
| **Mean Reciprocal Rank (MRR)** | $0.8029$ | **$0.9179$** | **$+0.1150$** |

### Top-$k$ Retrieval Parameter Sweep ($k \in \{2, 4, 8\}$)
- **$k = 2$:** **$93.33\%$** accuracy at **$500.9$ tokens** (Pareto-optimal operating point).
- **$k = 4$:** **$93.33\%$** accuracy at $905.1$ tokens ($1.8\times$ token spend with zero accuracy gain).
- **$k = 8$:** **$93.33\%$** accuracy at $1,760.7$ tokens ($3.5\times$ token spend; introduces context clutter).

---

## 7. Failure Case Taxonomy (10 Documented Cases)

Extracted directly from benchmark evaluation logs (`docs/error_analysis.md`):

| Case ID | Primary Failure Mode | Vulnerable System | Root Cause | Architectural Mitigation |
| :--- | :--- | :--- | :--- | :--- |
| **ERR_01** | Parametric Hallucination | System A (Prompting) | Zero context; guessing numbers | Dense retrieval grounding (RAG) |
| **ERR_02** | Confident OOS Fabrication | System B (Fine-Tuning) | Parametric overconfidence | Epistemic abstention evaluator |
| **ERR_03** | False Premise Acceptance | System B (Fine-Tuning) | Sycophancy to loaded questions | Premise verification tool |
| **ERR_04** | Multi-Tier Math Error | System A (Prompting) | Token probability failure on math | Sandboxed AST Calculator tool |
| **ERR_05** | Multi-Hop Synthesis Breakdown | System C (Basic RAG) | Single-pass context generation | ReAct iterative loop (LangGraph) |
| **ERR_06** | Table Row Bisecting Artifact | System C (Fixed Chunk) | Character window split table | Section-Aware Markdown chunker |
| **ERR_07** | Lost-in-the-Middle Phenomenon | System C (Basic RAG) | Context attention decay | Context reranking & chunk compression |
| **ERR_08** | Adversarial Policy Bypassing | System B (Fine-Tuning) | Prompt injection compliance | Hard policy negative constraint check |
| **ERR_09** | Over-Cautious False Refusal | System A (Prompting) | Over-tuned refusal prompt | Document grounding to confirm presence |
| **ERR_10** | Retrieval Lexical Gap Miss | System C (Basic RAG) | Query-document vocabulary gap | Agentic Query Rewriter tool |

---

## 8. Project Structure

```text
agentic-rag-eval/
├── app/                            # Streamlit Web Application
│   ├── app.py                      # Canonical Streamlit 6-mode dashboard
│   └── requirements.txt            # App-specific lightweight deployment requirements
├── app.py                          # Streamlit Community Cloud root entrypoint
├── Makefile                        # Project automation (install, test, pipeline, app)
├── config.yaml                     # Central configuration (paths, models, hyperparameters)
├── requirements.txt                # Full project dependencies
├── .env.example                    # Template for API keys (Gemini, Groq)
├── data/
│   ├── raw/
│   │   └── student_handbook.md     # 28,500-char fictional college handbook (10 chapters, 7 tables)
│   ├── eval/
│   │   └── golden_eval_set.json    # 105 validated QA pairs across 5 categories
│   └── processed/
│       ├── train_qa_pairs.jsonl    # 678 raw QA training pairs
│       ├── sft_train.jsonl         # 611 ChatML training pairs
│       └── sft_val.jsonl           # Validation split
├── docs/
│   ├── final_report.md             # Complete IEEE/ACM format academic capstone report
│   ├── presentation_slides.md      # 12-slide structured viva defense presentation
│   ├── VIVA_VOCE_GUIDE.md          # 20 in-depth Viva Voce questions & answers
│   ├── error_analysis.md           # 10 detailed failure case studies
│   ├── architecture.md             # Detailed architectural diagrams & specifications
│   └── syllabus_mapping.md         # B.Tech CS & AI curriculum topic mapping
├── notebooks/
│   └── qlora_finetune_colab.ipynb  # Self-contained Google Colab T4 GPU notebook
├── results/
│   ├── eval_results.csv            # 420 raw evaluation records
│   ├── eval_summary.json           # Aggregated metrics with 95% Bootstrap CIs
│   ├── ablations_summary.json      # Chunking, Top-k, and Query Rewriting results
│   ├── error_analysis.json         # Structured failure cases
│   ├── leakage_report.json         # Train/Eval contamination audit
│   ├── retrieval_metrics.json      # Hit@K and MRR metrics
│   ├── plots/                      # High-resolution generated benchmark figures
│   └── traces/                     # LangGraph JSON execution traces
├── scripts/                        # Standalone experiment and pipeline scripts
│   ├── run_eval_harness.py         # Full 420-run benchmark evaluation
│   ├── run_ablations.py            # Chunking, Top-k, and Query Rewriting ablations
│   ├── generate_plots.py           # Publication plot generator
│   └── extract_error_analysis.py   # Failure taxonomy extractor
├── src/                            # Core Python package
│   ├── chunking/                   # Fixed-size and section-aware chunkers
│   ├── retrieval/                  # BGE-small embeddings & FAISS vector store
│   ├── systems/                    # Systems A, B, C, D and agent tools
│   ├── evaluation/                 # LLM judge, bootstrap CI engine, eval runner
│   └── utils/                      # LLM client with backoff retry and cache
└── tests/                          # Clean, modular unit test suite (6 modules)
    ├── test_data.py                # Data pipeline, handbook, chunking, leakage
    ├── test_retrieval.py           # Embeddings, FAISS, retriever, metrics
    ├── test_systems.py             # Systems A, B, C, D and agent tools
    ├── test_evaluation.py          # Judge, bootstrap CI, eval artifacts
    ├── test_app.py                 # Streamlit application syntax and UI
    └── test_docs.py                # Documentation and metric integrity
```

---

## 9. Quickstart & Reproduction

### Prerequisites
- Python 3.10+
- macOS / Linux / Windows WSL

### 1. Setup Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
make install
```

### 2. Configure Environment Variables
```bash
cp .env.example .env
# Insert your free Gemini or Groq API key (optional: operates in offline mock mode without keys)
```

### 3. Run the Complete Test Suite
```bash
make test
# Or:
python3 -m unittest discover tests
```

### 4. Run the Full Experiment Pipeline
```bash
make pipeline
```

### 5. Launch the Streamlit Interactive Dashboard
```bash
make app
# Or:
python3 -m streamlit run app.py
```
Open **`http://localhost:8501`** to interact with all 4 systems, inspect ReAct agent traces, and browse failure cases.

---

## 10. Syllabus Mapping & Viva Voce Guide

- **Comprehensive Viva Voce Guide:** [`docs/VIVA_VOCE_GUIDE.md`](docs/VIVA_VOCE_GUIDE.md) (20 technical questions, formulas, and examiner follow-up traps).
- **12-Slide Presentation Outline:** [`docs/presentation_slides.md`](docs/presentation_slides.md)
- **Formal Academic Report:** [`docs/final_report.md`](docs/final_report.md)
- **Curriculum Syllabus Mapping:** [`docs/syllabus_mapping.md`](docs/syllabus_mapping.md)

---

## 11. License & Citation

Distributed under the MIT License. See `LICENSE` for more information.

```bibtex
@misc{choudhary2026agenticrag,
  author = {Choudhary, Sarvesh},
  title = {Agentic RAG with Evaluation Harness: Prompting vs Fine-Tuning vs RAG on Institutional Policy QA},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/sarveshDhayal/agentic-rag-eval}}
}
```
