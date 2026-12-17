FROM python:3.12-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app app
COPY static static
COPY data data
COPY reports/weekly-feedback.html reports/
ENV HOST=0.0.0.0 PORT=8080 PYTHONUNBUFFERED=1
USER nobody
CMD ["python", "-m", "app.server"]
