#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$PROJECT_DIR"

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo "========================================"
echo "  PaddleOCR Service Setup"
echo "========================================"

# Check for uv
if ! command -v uv &>/dev/null; then
    echo -e "${YELLOW}→ uv not found. Installing...${NC}"
    if command -v curl &>/dev/null; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    else
        echo -e "${RED}✗ curl is required to install uv${NC}"
        exit 1
    fi
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
echo -e "${GREEN}✓ uv: $(uv --version)${NC}"

# Create .env if missing
if [[ ! -f .env ]]; then
    cp .env.example .env
    echo -e "${GREEN}✓ Created .env from .env.example${NC}"
else
    echo -e "${YELLOW}⚠ .env already exists, keeping current${NC}"
fi

# Install dependencies
echo -e "${YELLOW}→ Installing Python dependencies...${NC}"
cd backend
uv sync
echo -e "${GREEN}✓ Dependencies installed${NC}"

echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  Setup complete!${NC}"
echo -e "${GREEN}  Run: make start${NC}"
echo -e "${GREEN}========================================${NC}"
