# Dockerfile for Passive Sonar Detection System
# Production-ready containerized deployment

FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    # Audio processing libraries
    libsndfile1 \
    libsndfile1-dev \
    ffmpeg \
    # Build tools (if needed for some packages)
    gcc \
    g++ \
    # Cleanup
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (for better caching)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY model.py .
COPY audio_processing.py .
COPY xai.py .
COPY train.py .
COPY app.py .
COPY generate_demo_data.py .
COPY setup.py .
COPY test_system.py .
COPY config.ini .
COPY LICENSE .
COPY *.md ./

# Create necessary directories
RUN mkdir -p checkpoints demo_data outputs/predictions outputs/explanations

# Generate demo data
RUN python generate_demo_data.py

# Expose Streamlit port
EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# Run the application
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]