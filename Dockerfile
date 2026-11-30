FROM python:3.10-slim

WORKDIR /app

# Install system dependencies required by OpenCV and image processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy dependencies list
COPY requirements.txt .

# Install CPU-optimized PyTorch first (keeps image size lightweight)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install remaining Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy all application code, models, and static assets
COPY . .

# Expose port (7860 is the default port for Hugging Face Spaces)
EXPOSE 7860

# Launch Flask inference server on port 7860
CMD ["python", "app.py", "--port", "7860"]
