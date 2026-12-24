# Telco AI QA Lab

![AI QA Tests](https://github.com/baoema/telco-ai-qa-lab/actions/workflows/tests.yml/badge.svg)

An AI Quality Engineering portfolio project focused on testing Retrieval-Augmented Generation (RAG) pipelines, answer grounding, unsupported information, hallucination-related behaviors, and LLM-as-a-Judge evaluation in a simulated telecommunications customer support environment.

## Project Overview

Telco AI QA Lab simulates a telecommunications customer support assistant that answers questions about billing, invoices, payment methods, and payment policies.

The project combines a keyword-based retrieval pipeline with Google's Gemini API to generate and evaluate AI-generated responses against a predefined knowledge base.

The main objectives are to demonstrate practical QA Engineering techniques applied to AI-powered conversational systems, including:

- Retrieval relevance and sufficiency.
- Context-grounded answer generation.
- Unsupported information detection.
- Safe response and abstention behavior.
- Heuristic answer grounding evaluation.
- LLM-as-a-Judge semantic evaluation.
- Cascade evaluation strategies.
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
Cascade Evaluation
```

### Evaluation Pipeline

```text
Golden Dataset
      |
      v
Evaluation Runner
      |
      +--------------------------+
      |                          |
      v                          v
Offline Evaluation       Real Gemini Evaluation
      |                          |
      v                          v
Simulated Answers        RAG + Gemini API
      |                          |
      v                          v
Heuristic Evaluation     Cascade Evaluation
      |                          |
      |                  +-------+-------+
      |                  |               |
      |                  v               v
      |             Heuristic PASS   FAIL / UNCERTAIN
      |                  |               |
      |                  v               v
      |              Final PASS      Gemini LLM Judge
      |                                  |
      |                                  v
      |                            Final Evaluation
      |                                  |
      +------------------+---------------+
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

### 6. Heuristic Answer Evaluation

The `AnswerEvaluator` analyzes generated answers against retrieved context using:

- Lexical content-word overlap.
- Numeric consistency.
- Rule-based unsupported claim detection.
- Relative date pattern detection.

The evaluator classifies results as:

- `PASS`
- `FAIL`
- `UNCERTAIN`

**Important:** These are heuristic checks, not a comprehensive semantic hallucination detector. They can produce false positives and false negatives.

### 7. LLM-as-a-Judge Evaluation

The `LLMJudgeEvaluator` uses Gemini as an independent evaluator when additional semantic assessment is required.

It evaluates four criteria:

- Relevance.
- Faithfulness.
- Correctness.
- Completeness.

Each criterion receives a score between 0.0 and 1.0.

The judge also identifies critical unsupported claims and returns a structured JSON evaluation.

The judge classifies its result as:

- `PASS`
- `FAIL`
- `UNCERTAIN`

This evaluation is model-based and should not be considered an absolute ground truth.

### 8. Cascade Evaluation

The `CascadeEvaluator` coordinates heuristic evaluation and Gemini LLM-as-a-Judge evaluation.

The evaluation strategy is designed to reduce unnecessary API calls.

**Decision flow:**

1. The heuristic evaluator runs first.
2. If the heuristic result is `PASS`, the evaluation finishes without calling Gemini as a judge.
3. If the result is `FAIL` or `UNCERTAIN`, the answer is sent to the LLM judge when supporting context is available.
4. Critical heuristic failures cannot be overridden by the LLM judge.
5. Judge execution errors are recorded separately.

Critical heuristic failures include:

- Empty answers.
- Unsupported numeric values.
- Detected unsupported claims.

The cascade reports the evaluation path and the final evaluation status.

**API usage:** The LLM judge is conditionally invoked. It does not run for every answer. Real RAG generation may still make its own Gemini API request.

### 9. Real Gemini Evaluation

The `RealGeminiEvaluator` evaluates actual RAG responses generated through Gemini.

It records:

- Test case ID.
- User question.
- Retrieved context.
- Generated answer.
- Abstention detection.
- Heuristic evaluation.
- LLM judge evaluation.
- Final evaluation status.
- Evaluation path.
- API and judge execution errors.

The evaluator also supports cases where abstention is an acceptable response.

### 10. Offline Evaluation

The offline evaluator uses predefined simulated answers to validate retrieval and heuristic grounding behavior without making external API calls.

This mode is suitable for repeatable regression testing and CI execution.

## Evaluation Metrics

The framework includes:

- Precision@K.
- Recall@K.
- Average Faithfulness (heuristic).
- Hallucination Detection Precision.
- Hallucination Detection Recall.
- Hallucination Detection F1-score.
- Evaluation Pass Rate.
- LLM judge execution counts.
- LLM judge execution errors.

Metrics depend on the predefined dataset and implemented evaluation rules. They should not be interpreted as universal measures of LLM reliability.

## Test Results

### Automated Regression Tests

| Metric | Result |
|---|---:|
| Total automated tests | 73 |
| Passed | 73 |
| Failed | 0 |
| Execution time | 1.22 seconds |

The test suite covers retrieval, RAG behavior, heuristic evaluation, LLM judge behavior, cascade decisions, and real evaluator integration.

Tests involving external API behavior use mocks. The automated regression suite does not require Gemini credentials or consume API quota.

### Previous Real Gemini Evaluation

The following results were obtained in an earlier real Gemini evaluation, before the cascade LLM-as-a-Judge integration:

| Metric | Result |
|---|---:|
| Golden Dataset cases | 10 |
| Completed cases | 10 |
| Passed | 10 |
| Failed | 0 |
| API execution errors | 0 |
| Pass Rate | 100% |
| Average Heuristic Faithfulness | 0.98 |

The evaluation used `gemini-3.5-flash-lite`.

**Evaluation scope:** The 100% pass rate applies only to that specific 10-case dataset and its configured evaluation criteria. Cases without retrieved context are handled by the RAG fallback response and do not invoke Gemini. Therefore, not all ten cases represent direct LLM evaluations.

These historical results are not presented as a benchmark of the newly integrated cascade judge.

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

**Note:** Real Gemini evaluation makes external API requests and may consume API quota. The RAG generation and conditional LLM judge calls can both consume quota.

## Project Limitations

Current implementation:

- Uses keyword-based retrieval rather than semantic vector search.
- Uses a small predefined knowledge base.
- Uses heuristic grounding and unsupported-claim detection.
- Uses an LLM judge whose evaluation is model-dependent.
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
- Add evaluation cost tracking.
- Expand CI/CD reporting and test coverage.

## Author

QA Automation Engineer | AI Quality Engineering | LLM Testing | Python | Pytest | Gemini API