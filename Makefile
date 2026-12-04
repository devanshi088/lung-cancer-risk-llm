PY ?= python

.PHONY: setup sample ingest train report pipeline api app test clean

setup:      ## install dependencies
	$(PY) -m pip install -r requirements.txt

sample:     ## synthetic data (only if you don't have the Kaggle CSV yet)
	$(PY) scripts/make_sample_data.py

ingest:     ## CSV -> clean -> SQLite
	$(PY) -m lcr.ingest

train:      ## SQLite -> Logistic Regression -> models/
	$(PY) -m lcr.train

report:     ## run every SQL insight -> reports/eda_report.md
	$(PY) -m lcr.insights --report

pipeline: ingest train report

api:        ## http://localhost:8000/docs
	uvicorn api.main:app --reload --port 8000

app:        ## http://localhost:8501
	streamlit run app/streamlit_app.py

test:
	$(PY) -m pytest -q

clean:
	rm -rf data/lung_cancer.db models/*.joblib models/*.json reports/*.md reports/*.json
