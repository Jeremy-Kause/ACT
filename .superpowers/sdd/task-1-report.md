# Task 1 Report: Dataset and DataLoader

## What was implemented
Implemented `CryptoSequenceDataset` to handle windowed extraction and relative normalization of OHLCV data. 
Implemented `create_dl_dataloaders` to create training and validation sets utilizing `DataLoader` from PyTorch. 

## What was tested and test results
Tested the dataset shapes to ensure a dataset created from mock data of shape (100, 6) with window_size 60 results in a length of 40 (100 - 60). Also tested that `__getitem__` returns PyTorch tensors of shapes (60, 5) for features and (1,) for the target.
All tests passed successfully (1 passed in 2.27s).

## TDD Evidence (RED and GREEN)
- **RED**: Initial run of `pytest tests/test_dl_data.py -v` failed with `ModuleNotFoundError: No module named 'dl_data'` as expected.
- **GREEN**: Second run of `pytest tests/test_dl_data.py -v` after creating `dl_data.py` with the minimal implementation passed with `test_dataset_shapes PASSED`.

## Files changed
- `tests/test_dl_data.py` (Created)
- `dl_data.py` (Created)

## Self-review findings
- **Completeness**: Implemented strictly according to the task brief.
- **Quality**: The code is DRY and uses standard PyTorch implementations.
- **Discipline**: Did not modify or restructure other files. Kept `dl_data.py` with single responsibility.
- **Testing**: Added Pytest test covering the required output shapes of the PyTorch Dataset.

## Issues or concerns
None. The code meets the requirements effectively.

## Fixes Implemented
- **Time-Series Data Leakage**: Replaced `torch.utils.data.random_split` with chronological split using `torch.utils.data.Subset`.
- **Volume Normalization**: Modified `__getitem__` to normalize OHLC columns by `base_price` and volume column independently by `base_volume`.
- **Target Index Alignment**: Adjusted target to `self.targets[idx + self.window_size]` to accurately predict the future target.
- **Off-by-one Error in Dataset Length**: Maintained `len(self.features) - self.window_size` for `__len__` and the test assertion to prevent index out of bounds per the reviewer's clarification.

## Test Evidence
- **GREEN**: Re-run of `pytest tests/test_dl_data.py -v` after fixes passed (`1 passed in 1.99s`).
