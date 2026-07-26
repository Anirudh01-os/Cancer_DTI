.PHONY: help install test train lint format clean demo ci

help:
	@echo "CancerDTI - Available Commands"
	@echo ""
	@echo "Setup:"
	@echo "  make install        Install all dependencies"
	@echo "  make install-dev    Install with dev dependencies"
	@echo ""
	@echo "Development:"
	@echo "  make test           Run unit tests with coverage"
	@echo "  make test-quick     Run tests without coverage"
	@echo "  make lint           Run code quality checks (flake8)"
	@echo "  make format         Format code with black"
	@echo "  make clean          Remove cache and build artifacts"
	@echo ""
	@echo "Training:"
	@echo "  make train          Train baseline toxicity classifier"
	@echo ""
	@echo "Demo:"
	@echo "  make demo           Run interactive Streamlit demo"
	@echo ""
	@echo "CI/CD:"
	@echo "  make ci             Run full CI pipeline (lint + test + train)"

install:
	pip install --upgrade pip
	pip install -r requirements.txt

install-dev:
	make install
	pip install pytest pytest-cov black flake8 mypy jupyter

test:
	pytest tests/ -v --cov=. --cov-report=html --cov-report=term-missing
	@echo "\n[INFO] Coverage report generated at htmlcov/index.html"

test-quick:
	pytest tests/ -v --tb=short

train:
	python scripts/train_toxicity_classifier.py

lint:
	@echo "[INFO] Running Flake8..."
	flake8 . --max-line-length=100 --ignore=E203,W503 --exclude=.venv,__pycache__,build,dist

format:
	@echo "[INFO] Formatting with black..."
	black . --line-length=100

clean:
	@echo "[INFO] Cleaning up..."
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache/ .mypy_cache/ htmlcov/ dist/ build/
	@echo "[INFO] Cleanup complete"

demo:
	streamlit run app.py

ci: clean lint test train
	@echo "\n[SUCCESS] Full CI pipeline completed!"
