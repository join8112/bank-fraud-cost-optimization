.PHONY: setup data simulate features eda train cost explain monitor dashboard-data app test pipeline all all-sim stress-test stress-seeds clean

PY ?= python

setup:
	pip install -r requirements.txt -c constraints.txt && pip install -e .

# real data: Kaggle PaySim (needs your own ~/.kaggle/kaggle.json or KAGGLE_USERNAME / KAGGLE_KEY)
data:
	./scripts/download_data.sh

# no Kaggle account needed: PaySim-style synthetic data with the same schema
simulate:
	$(PY) -m fraudcost.simulate

features:
	$(PY) -m fraudcost.build_features

eda:
	$(PY) -m fraudcost.eda

train:
	$(PY) -m fraudcost.train_evaluate

cost:
	$(PY) -m fraudcost.cost

explain:
	$(PY) -m fraudcost.explainability

monitor:
	$(PY) -m fraudcost.monitor

dashboard-data:
	$(PY) -m fraudcost.export_dashboard

app:
	streamlit run dashboard/app.py

test:
	$(PY) -m pytest -q tests

pipeline: features eda train cost explain monitor dashboard-data

all: data pipeline

# (insists on the simulated file even when the Kaggle csv is in the same folder)
all-sim: export FRAUD_SOURCE = simulated
all-sim: simulate pipeline

# Stress test: the noisier simulator, written to reports/stress_test and
# dashboard/data/stress_test so it never overwrites the real-data results.
STRESS_ENV = FRAUD_RAW_DIR=data/sim/raw FRAUD_DB_PATH=data/sim/fraud.duckdb \
	FRAUD_PROCESSED_DIR=data/sim/processed FRAUD_MODELS_DIR=data/sim/models \
	FRAUD_REPORTS_DIR=reports/stress_test FRAUD_DASH_DIR=dashboard/data/stress_test
stress-test:
	$(STRESS_ENV) $(MAKE) all-sim

# The same test on 20 simulated months: how much of the result is luck of the draw?
stress-seeds:
	$(STRESS_ENV) $(PY) -m fraudcost.stress_seeds

clean:
	rm -rf data/processed data/models data/fraud.duckdb
