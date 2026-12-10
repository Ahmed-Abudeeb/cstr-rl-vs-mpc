.PHONY: install test tune train evaluate figures gif app all

install:
	pip install -r requirements.txt && pip install -e .

test:
	pytest

tune:
	python scripts/tune_pid.py

train:
	python scripts/train_rl.py --algos ppo sac --seeds 0 1 2

evaluate:
	python scripts/evaluate.py

figures:
	python scripts/make_figures.py
	python scripts/make_gif.py

app:
	streamlit run app/streamlit_app.py

all: tune train evaluate figures
