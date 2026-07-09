"""Ensure the agent module can be imported offline (it builds ChatOpenAI at import time,
which requires an API key to exist). Real network is always mocked in the tests."""
import os

os.environ.setdefault("OPENAI_API_KEY", "sk-test-dummy")
os.environ.setdefault("FINNHUB_API_KEY", "test-dummy")
