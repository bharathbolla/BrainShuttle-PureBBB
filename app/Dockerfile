FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libxrender1 libxext6 libexpat1 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY .streamlit /app/.streamlit
COPY build_brainshuttle_bundle.py .
COPY brainshuttle_explorer.py .
COPY brainshuttle_explorer_bundle.joblib .

ENV PORT=8080
EXPOSE 8080

CMD ["streamlit", "run", "brainshuttle_explorer.py", "--server.port=8080", "--server.address=0.0.0.0", "--server.headless=true"]
