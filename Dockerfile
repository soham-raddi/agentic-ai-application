# Streamlit UI for the data-analysis agent.
#
#   docker build -t data-analysis-agent .
#   docker run --rm -p 8501:8501 --env-file .env data-analysis-agent
#
# This image packages the app; it is not the sandbox. LLM-written code still
# runs in a Jupyter kernel inside this same container (see README, Limitations).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /app

# Dependencies first, so code changes do not reinstall them.
COPY requirements.txt .

# Three things here make the install survive a slow or flaky connection:
# - the cache mount keeps every finished download between build attempts, so a
#   failed build does not start again from zero (the cache is not in the image)
# - a newer pip can resume a download that was cut off (--resume-retries)
# - a long timeout and more retries
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --timeout 120 --retries 10 --upgrade pip
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --timeout 120 --retries 10 --resume-retries 50 -r requirements.txt

COPY . .

# Run as an unprivileged user; the app only needs to write under /app/runs.
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8501

CMD ["streamlit", "run", "app/streamlit_app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
