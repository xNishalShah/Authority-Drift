FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir flask==3.1.2 waitress==3.0.2
COPY pipeline/dashboard.py /app/dashboard.py
RUN useradd -m appuser
USER appuser
EXPOSE 5002
CMD ["waitress-serve","--listen=0.0.0.0:5002","--max-request-body-size=1048576","dashboard:app"]
