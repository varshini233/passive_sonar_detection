# 🐳 Docker Deployment Guide

Complete guide for containerizing and deploying the Passive Sonar Detection System

---

## 📦 Available Docker Files

1. **Dockerfile** - Standard CPU-only deployment
2. **Dockerfile.gpu** - GPU-enabled for faster processing
3. **docker-compose.yml** - Orchestration for multiple services
4. **.dockerignore** - Excludes unnecessary files from image

---

## 🚀 Quick Start with Docker

### Method 1: Docker Compose (Recommended)

```bash
# Build and start the service
docker-compose up -d

# View logs
docker-compose logs -f

# Stop the service
docker-compose down
```

Access the application at: `http://localhost:8501`

### Method 2: Docker Build & Run

```bash
# Build the image
docker build -t sonar-detection:latest .

# Run the container
docker run -d \
  -p 8501:8501 \
  --name passive-sonar \
  sonar-detection:latest

# View logs
docker logs -f passive-sonar

# Stop the container
docker stop passive-sonar
```

---

## 🎮 GPU-Enabled Deployment

### Prerequisites
- NVIDIA GPU
- NVIDIA Docker runtime installed
- CUDA-capable drivers

### Build GPU Image

```bash
# Build GPU-enabled image
docker build -f Dockerfile.gpu -t sonar-detection:gpu .

# Run with GPU support
docker run -d \
  --gpus all \
  -p 8501:8501 \
  --name passive-sonar-gpu \
  sonar-detection:gpu
```

### Test GPU Availability

```bash
docker exec passive-sonar-gpu python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

---

## 📁 Volume Mounting

### Persist Data and Models

```bash
docker run -d \
  -p 8501:8501 \
  -v $(pwd)/demo_data:/app/demo_data \
  -v $(pwd)/checkpoints:/app/checkpoints \
  -v $(pwd)/outputs:/app/outputs \
  --name passive-sonar \
  sonar-detection:latest
```

This ensures:
- Demo data persists
- Trained models are saved
- Output results are accessible

---

## 🔧 Docker Compose Configuration

### Basic Configuration (docker-compose.yml)

```yaml
version: '3.8'

services:
  sonar-detection:
    build: .
    ports:
      - "8501:8501"
    volumes:
      - ./demo_data:/app/demo_data
      - ./checkpoints:/app/checkpoints
      - ./outputs:/app/outputs
    restart: unless-stopped
```

### Start Services

```bash
# Start in detached mode
docker-compose up -d

# Start with live logs
docker-compose up

# Scale the service (if needed)
docker-compose up -d --scale sonar-detection=3
```

### Stop Services

```bash
# Stop containers
docker-compose stop

# Stop and remove containers
docker-compose down

# Stop and remove volumes
docker-compose down -v
```

---

## 🏋️ Training in Docker

### Option 1: Using Docker Compose Profile

```bash
# Run training job
docker-compose --profile training up sonar-training

# View training progress
docker-compose logs -f sonar-training
```

### Option 2: Direct Docker Run

```bash
# Run training
docker run --rm \
  -v $(pwd)/demo_data:/app/demo_data \
  -v $(pwd)/checkpoints:/app/checkpoints \
  sonar-detection:latest \
  python train.py
```

### Option 3: Interactive Training Session

```bash
# Start interactive container
docker run -it --rm \
  -v $(pwd)/demo_data:/app/demo_data \
  -v $(pwd)/checkpoints:/app/checkpoints \
  sonar-detection:latest \
  /bin/bash

# Inside container, run training
python train.py
```

---

## 🔍 Container Management

### Check Container Status

```bash
# List running containers
docker ps

# List all containers
docker ps -a

# View container details
docker inspect passive-sonar
```

### View Logs

```bash
# Follow logs
docker logs -f passive-sonar

# View last 100 lines
docker logs --tail 100 passive-sonar

# View logs with timestamps
docker logs -t passive-sonar
```

### Execute Commands in Container

```bash
# Run interactive bash
docker exec -it passive-sonar /bin/bash

# Run Python script
docker exec passive-sonar python test_system.py

# Check GPU inside container
docker exec passive-sonar nvidia-smi
```

---

## 🌐 Production Deployment

### Environment Variables

Create `.env` file:

```bash
# .env
STREAMLIT_SERVER_PORT=8501
STREAMLIT_SERVER_ADDRESS=0.0.0.0
STREAMLIT_SERVER_HEADLESS=true
STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
STREAMLIT_SERVER_MAX_UPLOAD_SIZE=200
```

Use in docker-compose:

```yaml
services:
  sonar-detection:
    build: .
    env_file: .env
    # ... rest of config
```

### Behind Reverse Proxy (Nginx)

```nginx
# nginx.conf
server {
    listen 80;
    server_name sonar.yourdomain.com;

    location / {
        proxy_pass http://localhost:8501;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_cache_bypass $http_upgrade;
    }
}
```

### With SSL/TLS

```bash
docker run -d \
  -p 443:8501 \
  -v /path/to/ssl/cert.pem:/app/cert.pem \
  -v /path/to/ssl/key.pem:/app/key.pem \
  -e STREAMLIT_SERVER_SSL_CERT_FILE=/app/cert.pem \
  -e STREAMLIT_SERVER_SSL_KEY_FILE=/app/key.pem \
  sonar-detection:latest
```

---

## 📊 Resource Management

### Set Resource Limits

```bash
# Limit CPU and memory
docker run -d \
  --cpus="2.0" \
  --memory="4g" \
  --memory-swap="6g" \
  -p 8501:8501 \
  sonar-detection:latest
```

### In Docker Compose

```yaml
services:
  sonar-detection:
    # ... other config
    deploy:
      resources:
        limits:
          cpus: '2.0'
          memory: 4G
        reservations:
          cpus: '1.0'
          memory: 2G
```

---

## 🔐 Security Best Practices

### Run as Non-Root User

Add to Dockerfile:

```dockerfile
# Create non-root user
RUN useradd -m -u 1000 sonaruser && \
    chown -R sonaruser:sonaruser /app

# Switch to non-root user
USER sonaruser
```

### Scan for Vulnerabilities

```bash
# Install Docker Scout
docker scout quickview

# Scan image
docker scout cves sonar-detection:latest
```

### Use Secrets

```bash
# Create secret
echo "secret_value" | docker secret create my_secret -

# Use in compose
services:
  sonar-detection:
    secrets:
      - my_secret
```

---

## 🐛 Troubleshooting

### Container Won't Start

```bash
# Check logs
docker logs passive-sonar

# Check if port is already in use
netstat -ano | findstr :8501  # Windows
lsof -i :8501                  # Linux/Mac

# Try different port
docker run -d -p 8502:8501 sonar-detection:latest
```

### Out of Memory

```bash
# Check container stats
docker stats passive-sonar

# Increase memory limit
docker update --memory="8g" passive-sonar
```

### GPU Not Detected

```bash
# Check NVIDIA runtime
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi

# Verify PyTorch CUDA
docker exec passive-sonar python -c "import torch; print(torch.cuda.is_available())"
```

### Permission Denied

```bash
# Fix volume permissions
sudo chown -R $(id -u):$(id -g) ./checkpoints ./outputs

# Or run with user flag
docker run -d --user $(id -u):$(id -g) sonar-detection:latest
```

---

## 📦 Image Management

### Build Multi-Architecture Images

```bash
# Build for multiple platforms
docker buildx build \
  --platform linux/amd64,linux/arm64 \
  -t sonar-detection:multiarch \
  --push .
```

### Push to Registry

```bash
# Tag image
docker tag sonar-detection:latest your-registry/sonar-detection:latest

# Push to registry
docker push your-registry/sonar-detection:latest

# Pull from registry
docker pull your-registry/sonar-detection:latest
```

### Optimize Image Size

```bash
# Check image size
docker images sonar-detection

# Use multi-stage build (already in Dockerfile)
# Clean up
docker image prune -a
```

---

## 🔄 Update and Maintenance

### Update Container

```bash
# Pull latest code
git pull

# Rebuild image
docker-compose build

# Restart with new image
docker-compose up -d
```

### Backup Data

```bash
# Backup volumes
docker run --rm \
  -v passive-sonar_checkpoints:/data \
  -v $(pwd)/backup:/backup \
  alpine tar czf /backup/checkpoints.tar.gz -C /data .

# Restore volumes
docker run --rm \
  -v passive-sonar_checkpoints:/data \
  -v $(pwd)/backup:/backup \
  alpine tar xzf /backup/checkpoints.tar.gz -C /data
```

### Health Monitoring

```bash
# Check health status
docker inspect --format='{{.State.Health.Status}}' passive-sonar

# View health check logs
docker inspect --format='{{json .State.Health}}' passive-sonar | jq
```

---

## 🚢 Kubernetes Deployment (Advanced)

### Create Kubernetes Deployment

```yaml
# deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: sonar-detection
spec:
  replicas: 3
  selector:
    matchLabels:
      app: sonar-detection
  template:
    metadata:
      labels:
        app: sonar-detection
    spec:
      containers:
      - name: sonar-detection
        image: sonar-detection:latest
        ports:
        - containerPort: 8501
        resources:
          limits:
            memory: "4Gi"
            cpu: "2"
          requests:
            memory: "2Gi"
            cpu: "1"
---
apiVersion: v1
kind: Service
metadata:
  name: sonar-detection-service
spec:
  selector:
    app: sonar-detection
  ports:
  - port: 80
    targetPort: 8501
  type: LoadBalancer
```

Deploy:

```bash
kubectl apply -f deployment.yaml
kubectl get pods
kubectl get services
```

---

## 📝 Docker Commands Cheat Sheet

```bash
# Build
docker build -t sonar-detection .
docker-compose build

# Run
docker run -d -p 8501:8501 sonar-detection
docker-compose up -d

# Stop
docker stop passive-sonar
docker-compose down

# Logs
docker logs -f passive-sonar
docker-compose logs -f

# Execute
docker exec -it passive-sonar bash
docker exec passive-sonar python test_system.py

# Clean up
docker system prune -a
docker volume prune

# Images
docker images
docker rmi sonar-detection

# Containers
docker ps
docker ps -a
docker rm passive-sonar
```

---

## ✅ Deployment Checklist

- [ ] Docker and Docker Compose installed
- [ ] Project files organized correctly
- [ ] Dockerfile and docker-compose.yml configured
- [ ] Build successful
- [ ] Container starts without errors
- [ ] Application accessible on port 8501
- [ ] Volume mounts working
- [ ] Demo data generated
- [ ] Test inference working
- [ ] Resource limits appropriate
- [ ] Logs accessible
- [ ] Health checks passing
- [ ] Backup strategy in place

---

## 🎯 Summary

**CPU Deployment:**
```bash
docker-compose up -d
# Access: http://localhost:8501
```

**GPU Deployment:**
```bash
docker build -f Dockerfile.gpu -t sonar-detection:gpu .
docker run -d --gpus all -p 8501:8501 sonar-detection:gpu
```

**Training:**
```bash
docker-compose --profile training up sonar-training
```

**That's it! Your system is now containerized and ready for deployment! 🚀**