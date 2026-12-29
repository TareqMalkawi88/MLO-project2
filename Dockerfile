FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY agent ./agent
COPY guardrails ./guardrails
COPY observability ./observability

USER 10001

EXPOSE 8080 9101

CMD ["python", "-m", "agent.server"]
