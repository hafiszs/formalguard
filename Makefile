.PHONY: build test shell jupyter demo experiments

build:
	docker compose build

test:
	docker compose run --rm test

shell:
	docker compose run --rm dev

jupyter:
	docker compose up jupyter

demo:
	docker compose up demo

experiments:
	python experiments/credit_default/02_cross_model_audit.py
	python experiments/credit_default/03_shap_vs_formal.py
	python experiments/benchmarks/scaling.py
