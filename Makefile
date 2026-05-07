.PHONY: help setup start check format demo health warmup docker-build docker-up docker-down docker-logs clean
.DEFAULT_GOAL := help

help: ## Show this help message
	@echo "Standalone PaddleOCR - Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

setup: ## One-time install: uv, deps, and .env
	@./scripts/setup.sh

start: ## Run the FastAPI service locally on PORT or 8000
	cd backend && uv run python -m uvicorn main:app --host 0.0.0.0 --port $${PORT:-8000} --reload

check: ## Run backend lint and syntax checks
	cd backend && uv run ruff check .
	cd backend && uv run python -m compileall .

format: ## Format backend code
	cd backend && uv run ruff format .
	cd backend && uv run ruff check --fix .

health: ## Check service health (requires running server)
	@curl -fsS http://127.0.0.1:$${PORT:-8000}/api/v1/health | python -m json.tool

warmup: ## Warm up OCR engines (requires running server)
	@curl -fsS -X POST http://127.0.0.1:$${PORT:-8000}/api/v1/ocr/warmup \
	  -F 'languages=["en"]' | python -m json.tool

demo: ## Quick smoke test of a running server
	@./scripts/test_service.sh

docker-build: ## Build the CPU Docker image
	docker build -f deploy/Dockerfile -t paddleocr:latest .

docker-up: ## Start the service with Docker Compose
	@if [ ! -f .env ]; then cp .env.example .env; fi
	docker compose -f deploy/docker-compose.yml up -d --build

docker-down: ## Stop Docker Compose services
	docker compose -f deploy/docker-compose.yml down

docker-logs: ## Follow Docker Compose logs
	docker compose -f deploy/docker-compose.yml logs -f paddleocr

clean: ## Remove generated caches
	find . -name "*.pyc" -delete
	find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
	rm -rf ./.ruff_cache backend/.ruff_cache backend/.pytest_cache
