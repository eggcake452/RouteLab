FROM python:3.14-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt && useradd -m lab
COPY *.py ./
COPY docs/*.csv docs/
COPY .streamlit/config.toml .streamlit/
USER lab
EXPOSE 8517
CMD ["python","-m","streamlit","run","app.py","--server.address=0.0.0.0","--server.port=8517","--server.headless=true"]
