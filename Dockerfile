FROM python:3.13-alpine

RUN apk add --no-cache git openssh-client

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/

ENV HOME=/tmp \
    PYTHONUNBUFFERED=1

USER 65534:65534
EXPOSE 8080

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--proxy-headers", "--forwarded-allow-ips", "*"]
