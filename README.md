# Telco AI QA Lab

![AI QA Tests](https://github.com/baoema/telco-ai-qa-lab/actions/workflows/tests.yml/badge.svg)

An AI Quality Engineering portfolio project focused on testing Retrieval-Augmented Generation (RAG) pipelines, answer grounding, unsupported information, and hallucination-related behaviors in a simulated telecommunications customer support environment.

## Project Overview

Telco AI QA Lab simulates a telecommunications customer support assistant that answers questions about billing, invoices, payment methods, and payment policies.

The project combines a keyword-based retrieval pipeline with Google's Gemini API to evaluate AI-generated responses against a predefined knowledge base.

The main objectives are to demonstrate practical QA Engineering techniques applied to AI-powered conversational systems, including:

- Retrieval relevance and sufficiency.
- Context-grounded answer generation.
- Unsupported information detection.
- Safe response and abstention behavior.
- Heuristic grounding evaluation.
- Golden Dataset-based testing.
- Automated regression testing.

## Architecture

### RAG Pipeline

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
Gemini LLM Integration
      |
      v
Generated Answer
      |
      v
Answer Grounding Evaluation
```

### Evaluation Pipeline

```text
Golden Dataset
      |
      v
Evaluation Runner
      |
      +----------------------+
      |                      |
      v                      v
Offline Evaluation     Real Gemini Evaluation
      |                      |
      v                      v
Simulated Answers       RAG + Gemini API
      |                      |
      v                      v
Heuristic Evaluation   Heuristic Evaluation
      |                      |
      +-----------+----------+
                  |
                  v
             JSON Reports
```

## Technologies

- Python 3.11
- Google Gemini API
- Google Gen AI SDK
- Pytest
- LangChain Text Splitters
- Python-dotenv
- JSON
- Regular Expressions
- Git
- GitHub Actions

## Main Components

### 1. Knowledge Base

Loads telecommunications documentation containing billing information, invoice due dates, payment methods, and late payment policies.

### 2. Document Chunking

Splits documentation into smaller text segments using `RecursiveCharacterTextSplitter`.

### 3. Retrieval Pipeline

Retrieves relevant document chunks using keyword overlap and predefined synonyms.

**Current limitation:** Retrieval is keyword-based. Semantic embeddings and vector search are not implemented.

### 4. Gemini Integration

Connects to Google's Gemini API through the official Google Gen AI SDK.

The LLM service handles prompt submission, response generation, and API errors.

The RAG service combines retrieved documentation with system instructions to generate context-grounded answers.

The model is instructed to:

- Use only the provided context.
- Avoid inventing dates, prices, fees, or policies.
- Abstain when the available information is insufficient.
- Provide concise answers.

### 5. Golden Dataset

Contains 10 predefined test cases covering:

- Supported billing questions.
- Unsupported questions.
- Incorrect dates.
- Invented prices.
- Unsupported payment fee amounts.
- Unsupported account suspension claims.
- Appropriate abstention behavior.

The dataset includes expected behavior and configurable abstention criteria.

### 6. Answer Grounding Evaluation

The `AnswerEvaluator` analyzes generated answers against retrieved context using:

- Lexical content-word overlap.
- Numeric consistency.
- Rule-based unsupported claim detection.
- Relative date pattern detection.

**Important:** These are heuristic checks, not a comprehensive semantic hallucination detector. They can produce false positives and false negatives.

### 7. Real Gemini Evaluation

The `RealGeminiEvaluator` evaluates actual RAG responses generated through Gemini.

It records:

- Test case ID.
- User question.
- Retrieved context.
- Generated answer.
- Abstention detection.
- Grounding evaluation.
- Unsupported numbers and claims.
- Execution errors.

API execution errors are reported separately from evaluation failures.

The evaluator also supports cases where abstention is an acceptable response, even when some relevant context is available.

### 8. Offline Evaluation

The offline evaluator uses predefined simulated answers to validate retrieval and heuristic grounding behavior without making external API calls.

This mode is suitable for repeatable regression testing and CI execution.

## Evaluation Metrics

The framework includes:

- Precision@K
- Recall@K
- Average Faithfulness (heuristic)
- Hallucination Detection Precision
- Hallucination Detection Recall
- Hallucination Detection F1-score
- Evaluation Pass Rate

Metrics depend on the predefined dataset and the implemented evaluation rules. They should not be interpreted as universal measures of LLM reliability.

## Test Results

### Automated Regression Tests

| Metric | Result |
|---|---:|
| Total automated tests | 55 |
| Passed | 55 |
| Failed | 0 |
| Execution time | 1.13 seconds |

### Real Gemini Evaluation

| Metric | Result |
|---|---:|
| Golden Dataset cases | 10 |
| Completed cases | 10 |
| Passed | 10 |
| Failed | 0 |
| API execution errors | 0 |
| Pass Rate | 100% |
| Average Heuristic Faithfulness | 0.98 |

The real Gemini evaluation was executed using `gemini-3.5-flash-lite`.

**Evaluation scope:** The 100% pass rate applies only to this specific 10-case dataset and its configured evaluation criteria. Cases without retrieved context are handled by the RAG fallback response and do not invoke Gemini. Therefore, not all ten cases represent direct LLM evaluations.

## Continuous Integration

GitHub Actions automatically executes the automated test suite when code is pushed to the `main` branch or when a pull request targets `main`.

The workflow:

1. Checks out the repository.
2. Sets up Python 3.11.
3. Installs project dependencies.
4. Executes the Pytest suite.
5. Generates the offline AI QA evaluation report.
6. Uploads the JSON report as a downloadable workflow artifact.

The CI pipeline does not require Gemini API credentials and does not consume API quota.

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

### Run Automated Tests

```bash
pytest -v
```

The automated tests use mocks where external API behavior is involved. They do not require Gemini credentials or consume API quota.

### Run Offline Evaluation

```bash
python -m evaluation.run_evaluation
```

Generated report:

```text
reports/evaluation_report.json
```

### Run Real Gemini Evaluation

Configure your Gemini API key in a `.env` file:

```text
GEMINI_API_KEY=your_api_key
```

Keep `.env` out of version control. Never commit API credentials.

Run:

```bash
python -m evaluation.run_real_evaluation
```

Generated report:

```text
reports/gemini_evaluation_report.json
```

**Note:** Real Gemini evaluation makes external API requests and may consume API quota.

## Project Limitations

Current implementation:

- Uses keyword-based retrieval rather than semantic vector search.
- Uses a small predefined knowledge base.
- Uses heuristic grounding and unsupported-claim detection.
- Does not provide comprehensive semantic hallucination detection.
- Evaluates a limited Golden Dataset.
- Uses a rule-based abstention detector.
- Does not include production-scale load or adversarial testing.

## Future Improvements

- Implement semantic retrieval using embeddings.
- Expand the Golden Dataset with more realistic scenarios.
- Add adversarial prompt testing.
- Introduce multilingual evaluation.
- Improve semantic answer relevance and faithfulness evaluation.
- Add retrieval and response latency measurements.
- Introduce additional LLM evaluation metrics.
- Expand CI/CD reporting and test coverage.

## Author

QA Automation Engineer | AI Quality Engineering | LLM Testing | Python | Pytest | Gemini API