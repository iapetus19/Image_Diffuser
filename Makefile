PYTHON := .venv/bin/python

.PHONY: test benchmark studio serve

test:
	$(PYTHON) -m pytest tests/ -v

benchmark:
	PYTHONUNBUFFERED=1 $(PYTHON) -m lora_ablation.eval.runner

studio:
	PYTHONUNBUFFERED=1 $(PYTHON) -m uvicorn lora_ablation.api.server:app --host 127.0.0.1 --port 8000

serve:
	PYTHONUNBUFFERED=1 $(PYTHON) -m uvicorn lora_ablation.api.server:app --host 0.0.0.0 --port 8000
