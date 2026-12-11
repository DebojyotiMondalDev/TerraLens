# Models

This directory contains the trained deep learning model developed for TerraLens.

### Model Details

- **Architecture:** ResNet18
- **Pretrained Weights:** ImageNet
- **Framework:** PyTorch
- **Input Resolution:** 224 × 224
- **Output Classes:** 10
- **Training Approach:** Transfer Learning and Fine-Tuning

### Model File

- `terralens_resnet18.pth` – Saved model checkpoint containing the trained ResNet18 weights, class names, architecture information and input size.

### Training Strategy

**Stage 1 – Classification Layer Training**

- Froze the pretrained feature extraction layers.
- Trained the final classification layer for 2 epochs.

**Stage 2 – Deeper Fine-Tuning**

- Unfroze the final ResNet18 block (`layer4`).
- Fine-tuned `layer4` and the classification layer for 2 additional epochs using separate learning rates.

### Usage

The saved checkpoint can be loaded in PyTorch for satellite image classification and further inference using the model architecture defined in the TerraLens notebook.

The trained checkpoint is available directly in this repository under the `models/` directory.
