# Task 4 Report

## What I implemented
Implemented `dl_backtest.py` containing the `predict_dl` function. This function acts as the inference engine to read a trained PyTorch model (`.pth`) and generate a probability array matching the DataFrame index, preserving the size of the DataFrame and using a sliding window. 
I also created `tests/test_dl_backtest.py` to test the functionality.

## What I tested and test results
Tested the `predict_dl` function with mock data and a mock LSTM model. 
The test validates that:
- The output length matches the input DataFrame length.
- The initial `window_size - 1` rows produce `0.0` (because they don't have enough history to form a window).
- Subsequent rows produce probabilities between `0.0` and `1.0`.
Test results: PASSED.

## TDD Evidence
- **RED**: Ran the test before the implementation existed. Failed exactly as expected with `ModuleNotFoundError: No module named 'dl_backtest'`.
- **GREEN**: Implemented `dl_backtest.py` and reran the test, passing with `1 passed in 1.97s`.

## Files changed
- `tests/test_dl_backtest.py` (created)
- `dl_backtest.py` (created)

## Self-review findings
- Completeness: `predict_dl` matches the requested signature and handles device loading appropriately.
- Quality: Code is clean and minimal.
- Discipline: Followed TDD process strictly without modifying the XGBoost pipeline.
- Testing: Mock inference works as expected and returns probabilities of the correct shape. 
- Memory leaks: Used `torch.no_grad()` and extracted `.item()` from the tensor to avoid accumulating computation graphs or CUDA memory during backtesting.

## Any issues or concerns
None.

## Fix Report
- **Status**: DONE
- **Fixes**: Replaced single inference with batched `DataLoader` in `dl_backtest.py` for performance. Updated `test_dl_backtest.py` to use `tmp_path` fixture for safe file deletion and corrected off-by-one assertion index.
- **Tests**: Ran `$env:PYTHONPATH="."; .\venv\Scripts\pytest tests/test_dl_backtest.py -v`. All tests passed.
- **Commits**: `Fix dl_backtest.py inference bottleneck and test cleanup/assertions` (1 commit).
