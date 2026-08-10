# Use an official lightweight Python image
FROM python:3.11-slim

# Set the working directory
WORKDIR /app

# Copy the requirements file and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the repository (including pre-built indices)
COPY . .

# Cloud Run defaults to port 8080
EXPOSE 8080

# Command to run the Streamlit application and bind to Cloud Run's port
CMD ["streamlit", "run", "app.py", "--server.port=8080", "--server.address=0.0.0.0"]