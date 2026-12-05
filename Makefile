.PHONY: run test serve docker-run

run:
	python scripts/run_e2e_eval.py

test:
	python -m pytest -v

serve:
	python -m uvicorn src.main:app --host 0.0.0.0 --port 8000

docker-run:
	docker build -t yubi-voice-safety . && docker run --rm yubi-voice-safety