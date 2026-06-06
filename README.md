# Character-Level RNN for Name Classification

This project implements a character-level Recurrent Neural Network (RNN) using PyTorch to classify surnames into their respective languages of origin. It has been refactored to follow modern PyTorch best practices, including modular data loading and device-agnostic execution.

## Project Structure

- `main.py`: The entry point of the application. Handles configuration, data splitting, and coordinates training and evaluation.
- `CharRNN.py`: Defines the `CharRNN` model architecture.
- `NamesDataset.py`: Custom PyTorch `Dataset` that handles data loading, Unicode-to-ASCII conversion, and on-the-fly tensor transformation.
- `train.py`: Contains the training loop logic and evaluation functions (including confusion matrix plotting).
- `utils.py`: Utility functions for string processing, visualization, and label mapping.
- `data/`: Directory containing the dataset (text files for each language).

## Features

- **Memory Efficient**: Converts names to tensors on-the-fly during training.
- **Device Agnostic**: Automatically detects and uses CUDA, MPS (for Apple Silicon), or CPU.
- **Standardized Pipeline**: Uses `torch.utils.data.DataLoader` for batch management (batch size 1 to handle variable sequence lengths).
- **Visualization**: Generates loss plots and normalized confusion matrices to evaluate performance across all 18 languages.

## Installation

1. Ensure you have Python 3.8+ installed.
2. Install the required dependencies:
   ```bash
   pip install torch matplotlib numpy
   ```

## Usage

To train the model and see the evaluation results:

```bash
python main.py
```

## Dataset

The dataset should be located in `data/names/`, where each file is named after a language (e.g., `English.txt`, `Japanese.txt`) and contains one name per line.
