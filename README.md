
# Telco AI QA Lab

![AI QA Tests](https://github.com/baoema/telco-ai-qa-lab/actions/workflows/tests.yml/badge.svg)

An AI Quality Engineering portfolio project focused on testing retrieval pipelines, answer grounding, and hallucination detection in a simulated telecommunications customer support environment.

## Project Overview

Telco AI QA Lab simulates a telecommunications support system that handles customer questions about billing, payment methods, invoices, and technical support.

The project implements an automated evaluation framework to assess:

- Retrieval relevance.
- Retrieval sufficiency.
- Answer grounding.
- Unsupported information.
- Hallucination detection heuristics.
- Evaluation metrics.

The main goal is to demonstrate practical QA Engineering techniques applied to AI-powered conversational systems.

## Architecture

```text
Knowledge Base
      |
      v
Document Chunking
      |
      v
Keyword-Based Retrieval
      |
      v
Retrieved Context
      |
      v
Answer Evaluation
      |
      v
Golden Dataset Evaluation
      |
      v
JSON Evaluation Report
```

## Technologies

- Python 3.11
- Pytest
- LangChain Text Splitters
- JSON
- Regular Expressions
- Git
- GitHub Actions

## Main Components

### 1. Knowledge Base

Loads telecommunications documentation containing billing information and payment policies.

### 2. Document Chunking

Splits documentation into smaller text segments using `RecursiveCharacterTextSplitter`.

### 3. Retrieval Pipeline

Retrieves relevant document chunks using keyword overlap.

**Note:** The current implementation uses keyword-based retrieval. It does not yet implement semantic embeddings or vector search.

### 4. Golden Dataset

Contains 10 predefined test cases covering:

- Supported questions.
- Unsupported questions.
- Incorrect dates.
- Invented prices.
- Unsupported payment fees.
- Unsupported account suspension claims.

### 5. Answer Grounding Evaluation

Evaluates generated or simulated answers against retrieved context using:

- Lexical overlap.
- Numeric consistency.
- Rule-based unsupported claim detection.

The evaluator uses heuristic checks and is not a comprehensive semantic hallucination detector.

### 6. Retrieval Classification

Classifies retrieval outcomes into three categories:

- `RELEVANT_AND_SUFFICIENT`
- `RELEVANT_BUT_INSUFFICIENT`
- `IRRELEVANT`

Classification currently relies on keyword overlap and predefined evaluation conditions.

### 7. Evaluation Metrics

The framework calculates:

- Precision@K
- Recall@K
- Average Faithfulness
- Hallucination Detection Precision
- Hallucination Detection Recall
- Hallucination Detection F1-score

## Test Results

Current automated test suite:

| Metric | Result |
|---|---:|
| Total automated tests | 36 |
| Passed | 36 |
| Failed | 0 |
| Golden Dataset cases | 10 |
| Evaluation Pass Rate | 100% |
| Average Precision@K | 0.83 |
| Average Recall@K | 1.00 |
| Average Faithfulness | 0.79 |
| Hallucination Detection F1 | 1.00 |

These results apply to the current predefined dataset and heuristic evaluation implementation. They should not be interpreted as proof of production-level AI reliability.

## Continuous Integration

GitHub Actions automatically runs the test suite when code is pushed to the `main` branch or when a pull request targets `main`.

The workflow:

1. Checks out the repository.
2. Sets up Python 3.11.
3. Installs project dependencies.
4. Executes the automated Pytest suite.
5. Generates the AI QA evaluation report.
6. Uploads the JSON report as a downloadable workflow artifact.

Evaluation reports are retained as GitHub Actions artifacts for 30 days.

## How to Run

Clone the repository:

```bash
git clone https://github.com/baoema/telco-ai-qa-lab.git
cd telco-ai-qa-lab
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run automated tests:

```bash
pytest -v
```

Run the AI evaluation:

```bash
python -m evaluation.run_evaluation
```

The evaluation report is generated at:

```text
reports/evaluation_report.json
```

## Project Limitations

Current implementation:

- Uses keyword-based retrieval rather than semantic search.
- Does not connect to a real LLM.
- Uses simulated answers for evaluation.
- Uses heuristic grounding and hallucination checks.
- Evaluates a small predefined Golden Dataset.

## Future Improvements

- Integrate a real LLM.
- Implement semantic retrieval with embeddings.
- Add RAG evaluation metrics.
- Expand the Golden Dataset.
- Introduce automated regression testing.
- Extend CI/CD reporting.
- Evaluate answer relevance and faithfulness with more advanced methods.

## Author

QA Automation Engineer | AI Quality Engineering | LLM Testing | Python | Pytest
