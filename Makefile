.PHONY: setup doctor run laws caselaw index samples analyze eval eval-contracts test lint audit

setup:          ## create venv and install everything (incl. spaCy German model)
	uv sync --extra dev

doctor:         ## verify tesseract, models, key, corpus, index
	uv run python -m contract_checker.doctor

run:            ## start the Streamlit app
	uv run streamlit run app.py

laws:           ## download + parse the statute corpora, tenancy and employment (step 2)
	uv run python scripts/download_laws.py --contract-type tenancy
	uv run python scripts/download_laws.py --contract-type employment

caselaw:        ## download court decisions (BGH tenancy, BAG employment) since 2010
	uv run python scripts/download_caselaw.py

index:          ## build the local vector indexes: statutes and court decisions, per type
	uv run python scripts/build_index.py --contract-type tenancy
	uv run python scripts/build_index.py --contract-type employment --no-smoke
	uv run python scripts/build_index.py --contract-type tenancy --corpus caselaw
	uv run python scripts/build_index.py --contract-type employment --corpus caselaw

analyze:        ## end-to-end run on the sample contract via OpenRouter
	uv run python scripts/analyze_sample.py

eval:           ## run the labelled clauses through the agent, write docs/EVALUATION.md (costs API credit)
	uv run python scripts/evaluate.py

eval-contracts: ## run the 16 composed employment contracts through the pipeline (costs API credit)
	uv run python -m scripts.evaluate_contracts

test:
	uv run pytest -q

lint:
	uv run ruff check .

audit:          ## dependency vulnerability scan
	uv run pip-audit --skip-editable --progress-spinner off

samples:        ## generate fictional test contracts in data/samples/
	uv run python scripts/make_sample_contract.py
