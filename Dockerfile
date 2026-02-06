# Use official Python runtime as base image
FROM python:3.9-slim

# Set working directory in container
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    libgthread-2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire project
COPY . .

# Set environment variable for CUDA visibility (CPU only in container by default)
ENV CUDA_VISIBLE_DEVICES=""

# Set Python path
ENV PYTHONPATH=/app

# Default command (can be overridden)
CMD ["python", "-c", "print('Katki Thesis Docker Container Ready! Use: docker run -it katki_thesis bash')"]
