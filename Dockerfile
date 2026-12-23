FROM python:3.12

WORKDIR /opt/tracecc
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/opt/venv/bin:${PATH}"

# Only install locked dependencies. Compose mounts the application at runtime.
RUN python -m pip install --no-cache-dir uv==0.13.7
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache

WORKDIR /work
ENV HOME=/tmp PYTHONPATH=/opt/tracecc/src PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "-m", "tracecc"]
CMD ["--help"]
