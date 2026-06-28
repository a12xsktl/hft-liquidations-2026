Add benchmark pipeline and overnight experiment runner
## Summary

This PR adds a benchmark pipeline for evaluating liquidation-based maker filters.

### Changes

- Added benchmark pipeline implementation.
- Added overnight experiment runner.
- Included heuristic and ML-based evaluation workflow.
- Supports BTCUSDT and ETHUSDT benchmark experiments.

### Files

- `liq_filter_pipeline_day.py`
- `run_overnight_models.py`

### Notes

The pipeline provides a reproducible workflow for training and evaluating liquidation-based maker filters using both heuristic and machine learning approaches.
