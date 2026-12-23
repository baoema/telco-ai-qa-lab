from chatbot.retrieval_pipeline import RetrievalPipeline


def test_pipeline_retrieves_billing_information():
    pipeline = RetrievalPipeline()

    results = pipeline.retrieve_context("When is my invoice due?")

    assert len(results) > 0
    assert any("January 15, 2027" in chunk for chunk in results)


def test_pipeline_returns_empty_for_unknown_query():
    pipeline = RetrievalPipeline()

    results = pipeline.retrieve_context("How do I repair my television?")

    assert results == []