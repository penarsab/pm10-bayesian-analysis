PYTHON ?= python

.PHONY: data fit evaluate figures model-comparison all

data:
	$(PYTHON) -m src.data.prepare_data
	$(PYTHON) -m src.data.audit_data

fit:
	$(PYTHON) -m src.models.fit_stan --scope cv
	$(PYTHON) -m src.models.fit_stan --scope final
	$(PYTHON) -m src.models.export_inference_data --scope all --posterior-summary

evaluate:
	$(PYTHON) -m src.baselines.run_reference_models
	$(PYTHON) -m src.models.posterior_predict --scope all
	$(PYTHON) -m src.evaluation.metrics
	$(PYTHON) -m src.evaluation.diagnostics
	$(PYTHON) -m src.evaluation.loo_waic

figures:
	$(PYTHON) -m src.analysis.prior_predictive
	$(PYTHON) -m src.evaluation.posterior_predictive_checks
	$(PYTHON) -m src.evaluation.parameter_effects
	$(PYTHON) -m src.evaluation.sensitivity

model-comparison:
	$(PYTHON) -m src.evaluation.loo_waic

all: data fit evaluate figures
