# Start from the official MLflow image
FROM ghcr.io/mlflow/mlflow:latest

# Install the packages from the requirements file
RUN pip install psycopg2-binary boto3