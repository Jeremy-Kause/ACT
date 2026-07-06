# Task 2 Report: LSTM Model Architecture

## What was implemented
Implemented the `CryptoLSTM` PyTorch model in `dl_model.py`. The model consists of an LSTM layer (configured for input features=5, hidden_size=64, num_layers=2) followed by a fully connected dense layer (hidden_size -> 32 -> 1) with ReLU activation and dropout for regularization. 

## What was tested and test results
Created a `test_model_forward` unit test in `tests/test_dl_model.py` that verifies the output shape given a batch input with the expected feature length and sequence window (`32, 60, 5`). The test asserts that the output shape is exactly `(32, 1)`, and that it correctly provides raw logits instead of probabilities.

## TDD Evidence
- **RED**: Initially ran the test module before creating `dl_model.py`, resulting in the expected `ModuleNotFoundError: No module named 'dl_model'`.
- **GREEN**: Implemented `CryptoLSTM` exactly as specified, and the test passed without any errors (1 passed). 

## Files Changed
- Created `dl_model.py`
- Created `tests/test_dl_model.py`

## Self-Review Findings
- **Completeness**: The model adheres exactly to the requirements listed in the brief. 
- **Quality**: The code is DRY and properly documented with comments.
- **Discipline**: Used the `venv` environment for testing, and strictly adhered to the TDD sequence.
- **Testing**: A fast execution automated unit test guarantees that output structures are formatted correctly. No external pipeline code was modified.

## Issues or Concerns
None. The implementation cleanly accepts the defined `(Batch, 60, 5)` tensor from the DataLoader (handled in Task 1) and correctly formats logits for the upcoming training steps.
