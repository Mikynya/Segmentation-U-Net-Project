# Semantic Segmentation U-Net Project

## Overview
This project implements a U-Net model for semantic segmentation using PyTorch. It allows for training on custom datasets (provided as ZIP archives) with configurable hyperparameters.

## Installation

1.  **Clone the repository** (if applicable).
2.  **Install Dependencies**:
    The project includes a Conda environment file `config/emp23.yml`. You can create the environment using:
    ```bash
    conda env create -f config/emp23.yml
    ```
    *Note: The environment file was exported from Windows. If you are on Linux/macOS and encounter issues, you might need to install the key dependencies manually:*
    ```bash
    conda create -n unet_project python=3.10
    conda activate unet_project
    conda install pytorch torchvision pytorch-cuda=12.1 -c pytorch -c nvidia
    pip install pyyaml opencv-python tqdm tensorboard pillow
    ```

## Configuration

The training is controlled by a YAML configuration file (e.g., `config/config_train.yml`).

### Key Parameters:
-   `file_path_data`: Absolute path to your dataset ZIP file (e.g., `K:\new\pythonProject\datasets\archive.zip`).
    -   *Note: The script expects the ZIP to contain images and masks that will be extracted.*
-   `ModelName`: Architecture name (currently only `'Unet'` is supported).
-   `paramUnet`: U-Net parameters `[in_channels, num_classes, layers]`.
-   `batch_size`: Batch size for training.
-   `epoch`: Number of training epochs.
-   `device`: *Ignored by script*. The code automatically selects `'cuda'` if available, otherwise `'cpu'`.
-   `save_model`: *Ignored by script*. The model is always saved if validation improves.

## Usage

### Training
To start training, run the `train.py` script and pass the path to your configuration file:

```bash
python train.py -config config/config_train.yml
```

### Output
-   **Checkpoints**: The best model weights will be saved to the `best_arch/` directory (ensure this directory exists).
-   **Logs**: Training logs (loss) are saved to `runs/experiment` and can be viewed with TensorBoard.

### Viewing Logs
```bash
tensorboard --logdir=runs
```

## Dataset Structure
The system expects a ZIP file. The `dataload.py` script will extract it. The expected internal structure after extraction is tailored for `images` and `masks` folders.
