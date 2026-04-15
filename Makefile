SHELL := /bin/bash

.DEFAULT_GOAL := help

PYTHON ?= python
COMPOSE ?= docker compose
COMPOSE_FILE := docker-compose.yml

.PHONY: help
help: ## Show available commands
	@echo "TRUSTFLOW - Commands"
	@echo "================================"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-28s\033[0m %s\n", $$1, $$2}'

.PHONY: up
up: ## Start default 9-service paper stack
	@$(COMPOSE) -f $(COMPOSE_FILE) up -d --build

.PHONY: up-scalability
up-scalability: ## Start stack with optional second Spark worker
	@$(COMPOSE) -f $(COMPOSE_FILE) --profile scalability up -d --build

.PHONY: down
down: ## Stop stack and remove containers
	@$(COMPOSE) -f $(COMPOSE_FILE) down

.PHONY: ps
ps: ## Show stack status
	@$(COMPOSE) -f $(COMPOSE_FILE) ps

.PHONY: logs
logs: ## Tail stack logs
	@$(COMPOSE) -f $(COMPOSE_FILE) logs -f

.PHONY: test-unit
test-unit: ## Run unit tests
	@$(PYTHON) -m pytest tests/unit -q

.PHONY: test-integration
test-integration: ## Run integration tests
	@$(PYTHON) -m pytest tests/integration -q

.PHONY: reproduce-table1
reproduce-table1: ## Reproduce Table I significance evidence (McNemar)
	@$(PYTHON) scripts/run_mcnemar_table1.py

.PHONY: reproduce-table2
reproduce-table2: ## Recompute latency summary for Table II
	@$(PYTHON) scripts/generate_scalability_report.py

.PHONY: reproduce-table3
reproduce-table3: ## Reproduce diversity threshold evidence for Table III
	@$(PYTHON) scripts/reproduce_table3_w5_v2.py

.PHONY: reproduce-figure2
reproduce-figure2: ## Regenerate SHAP feature importance figure
	@$(PYTHON) scripts/reproduce_figure2_shap.py