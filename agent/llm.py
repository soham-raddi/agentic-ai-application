"""LLM access: ChatGroq configured from environment variables.

    GROQ_API_KEY   required (environment or a .env file in the project root)
    GROQ_MODEL     required, the Groq model name (no default in code)
"""
from __future__ import annotations

import os

from pydantic import ValidationError

STRUCTURED_ATTEMPTS = 3
# Ceiling on the tokens one reply may use (including the model's reasoning),
# so a runaway reply cannot eat the rate limit. Normal replies are far smaller.
MAX_OUTPUT_TOKENS = 4096
# How many times one LLM call is retried after a rate-limit error. Groq's free
# tier allows about 8,000 tokens per minute and one question uses more, so calls
# regularly hit the per-minute limit. The client waits as long as Groq asks (up
# to 60 s) before each retry, so a question slows down instead of failing.
# The daily limit cannot be waited out; those calls still fail after the retries.
MAX_RETRIES = 8
# How structured output is requested. "json_schema" constrains the model's
# output to the schema. "function_calling" proved unreliable in testing: for a
# one-field answer of "C" the model tried to call a tool named "csharp".
STRUCTURED_METHOD = "json_schema"


def get_llm(model: str | None = None, temperature: float = 0.0):
    from dotenv import load_dotenv
    from langchain_groq import ChatGroq

    load_dotenv()
    if not os.environ.get("GROQ_API_KEY"):
        raise RuntimeError(
            "GROQ_API_KEY is not set. Put it in your environment or in a .env file "
            "in the project root (GROQ_API_KEY=...)."
        )
    model = model or os.environ.get("GROQ_MODEL")
    if not model:
        raise RuntimeError(
            "GROQ_MODEL is not set. Put the Groq model name in your environment or in "
            "the .env file (GROQ_MODEL=...). See .env.example."
        )
    return ChatGroq(
        model=model,
        temperature=temperature,
        max_tokens=MAX_OUTPUT_TOKENS,
        max_retries=MAX_RETRIES,
    )


def _retryable_errors() -> tuple[type[BaseException], ...]:
    """Errors that mean 'the model produced malformed output', worth another try.

    Auth, rate-limit and network errors are deliberately not here: the client
    already retries those, and repeating them hides the real problem.
    """
    from langchain_core.exceptions import OutputParserException

    errors: list[type[BaseException]] = [ValidationError, OutputParserException]
    try:
        from groq import BadRequestError  # raised for a failed tool call

        errors.append(BadRequestError)
    except ImportError:
        pass
    return tuple(errors)


def structured_call(llm, schema, messages, attempts: int = STRUCTURED_ATTEMPTS):
    """Invoke `llm` and return a validated `schema` instance.

    Retries when the model returns output that does not fit the schema.
    """
    # strict=True makes Groq enforce the schema instead of treating it as a hint
    runnable = llm.with_structured_output(schema, method=STRUCTURED_METHOD, strict=True)
    retryable = _retryable_errors()
    last_error: BaseException | None = None
    for _ in range(attempts):
        try:
            result = runnable.invoke(messages)
        except retryable as exc:
            last_error = exc
            continue
        if result is not None:
            return result
        last_error = ValueError("model returned no structured output")
    raise RuntimeError(
        f"LLM did not produce a valid {schema.__name__} after {attempts} attempts: {last_error}"
    )
