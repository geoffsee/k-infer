# k-infer — common developer targets
# Usage: make <target>

KOTLIN  := ./kotlin
SCRIPTS := ./scripts
HEALTH  := http://127.0.0.1:8080/health

.DEFAULT_GOAL := help

.PHONY: help build test check clean \
	run desktop server web package package-desktop package-app health

help: ## Show this help
	@awk 'BEGIN {FS = ":.*##"; printf "\nTargets:\n"} \
		/^[a-zA-Z0-9_-]+:.*?##/ { printf "  %-18s %s\n", $$1, $$2 }' $(MAKEFILE_LIST)

build: ## Compile the whole project
	$(KOTLIN) build

test: ## Run all tests
	$(KOTLIN) test

check: ## Run project checks
	$(KOTLIN) check

clean: ## Remove build output and caches
	$(KOTLIN) clean

run: desktop ## Alias for desktop

desktop: ## Run desktop app (boots server if needed)
	$(KOTLIN) run -m desktopApp

server: ## Run the Ktor server only
	$(KOTLIN) run -m server

web: ## Start server (if needed) + Wasm web client
	$(SCRIPTS)/dev-web.sh

package: package-desktop ## Alias for package-desktop

package-desktop: ## Package desktop executable into build/dist/desktop
	$(SCRIPTS)/package-desktop.sh

package-app: ## Build the standalone macOS k-infer.app into build/dist/desktop
	$(SCRIPTS)/package-desktop.sh --app

health: ## Check localhost by default (override with HEALTH=https://host/health)
	@curl -sf "$(HEALTH)" | python3 -m json.tool
