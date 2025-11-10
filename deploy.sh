#!/bin/bash
set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Load environment variables
if [ -f .env ]; then
    export $(cat .env | grep -v '^#' | xargs)
else
    echo -e "${RED}Error: .env file not found!${NC}"
    echo "Please copy .env.example to .env and configure it."
    exit 1
fi

# Function to print colored output
print_step() {
    echo -e "${BLUE}==>${NC} $1"
}

print_success() {
    echo -e "${GREEN}✓${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}⚠${NC} $1"
}

print_error() {
    echo -e "${RED}✗${NC} $1"
}

# ASCII Art Header
cat << "EOF"
╔═══════════════════════════════════════════════════════════════╗
║                                                               ║
║     Hunyuan3D-2 RunPod Serverless Deployment Tool           ║
║     Version 1.0.0                                            ║
║                                                               ║
╚═══════════════════════════════════════════════════════════════╝
EOF

echo ""
print_step "Starting deployment process..."
echo ""

# Check Docker
print_step "Checking Docker installation..."
if ! command -v docker &> /dev/null; then
    print_error "Docker is not installed!"
    echo "Please install Docker first: https://docs.docker.com/get-docker/"
    exit 1
fi

if ! docker info > /dev/null 2>&1; then
    print_error "Docker daemon is not running!"
    echo "Please start Docker and try again."
    exit 1
fi
print_success "Docker is running"

# Check disk space
print_step "Checking disk space..."
AVAILABLE_SPACE=$(df -BG . | awk 'NR==2 {print $4}' | sed 's/G//')
if [ "$AVAILABLE_SPACE" -lt 100 ]; then
    print_warning "Less than 100GB available disk space ($AVAILABLE_SPACE GB)"
    echo "The build process requires significant disk space for models."
    read -p "Continue anyway? (y/n): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
else
    print_success "$AVAILABLE_SPACE GB available disk space"
fi

# Login to GitHub Container Registry
print_step "Logging into GitHub Container Registry..."
echo $GITHUB_TOKEN | docker login ghcr.io -u $GITHUB_USERNAME --password-stdin
if [ $? -ne 0 ]; then
    print_error "Failed to login to GitHub Container Registry"
    exit 1
fi
print_success "Logged into ghcr.io"

# Build Docker image
print_step "Building Docker image (this will take 30-60 minutes)..."
echo "Image: ${IMAGE_NAME}:${IMAGE_TAG}"
echo ""

BUILD_START=$(date +%s)

docker build \
    --platform ${BUILD_PLATFORM} \
    --progress=plain \
    --network=host \
    -t ${IMAGE_NAME}:${IMAGE_TAG} \
    -t ${IMAGE_NAME}:$(date +%Y%m%d-%H%M%S) \
    .

if [ $? -ne 0 ]; then
    print_error "Docker build failed!"
    exit 1
fi

BUILD_END=$(date +%s)
BUILD_TIME=$((BUILD_END - BUILD_START))
BUILD_MINUTES=$((BUILD_TIME / 60))

# Get image size
IMAGE_SIZE=$(docker image inspect ${IMAGE_NAME}:${IMAGE_TAG} --format='{{.Size}}' | numfmt --to=iec)
print_success "Image built successfully in ${BUILD_MINUTES} minutes"
echo "Image size: ${IMAGE_SIZE}"

# Push to registry
print_step "Pushing image to GitHub Container Registry..."
docker push ${IMAGE_NAME}:${IMAGE_TAG}
if [ $? -ne 0 ]; then
    print_error "Failed to push image to registry"
    exit 1
fi
print_success "Image pushed successfully"

# Create RunPod endpoint using API
print_step "Creating RunPod endpoint..."

RUNPOD_RESPONSE=$(curl -s -X POST https://api.runpod.io/v2/endpoint/template \
    -H "Authorization: Bearer ${RUNPOD_API_KEY}" \
    -H "Content-Type: application/json" \
    -d '{
        "name": "Hunyuan3D-2",
        "imageName": "'${IMAGE_NAME}:${IMAGE_TAG}'",
        "dockerArgs": "",
        "containerDiskInGb": 10,
        "volumeInGb": 0,
        "volumeMountPath": "",
        "env": [
            {"key": "CUDA_VISIBLE_DEVICES", "value": "0"},
            {"key": "MODEL_CACHE_DIR", "value": "/workspace/models"}
        ]
    }')

TEMPLATE_ID=$(echo $RUNPOD_RESPONSE | python3 -c "import sys, json; print(json.load(sys.stdin).get('id', ''))")

if [ -z "$TEMPLATE_ID" ]; then
    print_warning "Could not create template automatically"
    echo "Please create it manually in RunPod console"
else
    print_success "Template created: $TEMPLATE_ID"
fi

# Output summary
echo ""
echo "═══════════════════════════════════════════════════════════════"
echo -e "${GREEN}Deployment Complete!${NC}"
echo "═══════════════════════════════════════════════════════════════"
echo ""
echo "Image URL: ${IMAGE_NAME}:${IMAGE_TAG}"
echo "Image Size: ${IMAGE_SIZE}"
echo "Build Time: ${BUILD_MINUTES} minutes"
echo ""
echo "Next steps:"
echo "1. Go to RunPod Console: https://console.runpod.io/serverless"
echo "2. Create a new endpoint using your template"
echo "3. Select GPU: RTX 4090 or A5000 (24GB VRAM)"
echo "4. Configure workers: Min 0, Max 5"
echo "5. Update .env with your RUNPOD_ENDPOINT_ID"
echo "6. Run: python3 test_endpoint.py"
echo ""
