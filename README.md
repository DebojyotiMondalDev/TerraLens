# TerraLens

### Satellite Image Classification and Explainable AI

TerraLens is a deep learning project that classifies satellite images into
10 land-cover categories using transfer learning and explains predictions
with Grad-CAM.

The project uses a pretrained ResNet18 model and fine-tunes it on the
EuroSAT RGB dataset.

## Features

- Satellite image classification across 10 categories
- ImageNet-pretrained ResNet18
- Transfer learning and deeper fine-tuning
- Training and validation performance visualization
- Confusion matrix and classification report
- Grad-CAM visual explanations
- Custom image prediction with top-3 results
- Saved model weights for later inference

## Dataset

EuroSAT RGB dataset

- Total images: 27,000
- Number of classes: 10
- Training images: 18,900
- Validation images: 4,050
- Testing images: 4,050

### Land-cover categories

1. AnnualCrop
2. Forest
3. HerbaceousVegetation
4. Highway
5. Industrial
6. Pasture
7. PermanentCrop
8. Residential
9. River
10. SeaLake

The dataset was divided using stratified sampling with a 70:15:15 split.

## Model Architecture

- Base model: ResNet18
- Pretrained weights: ImageNet
- Input resolution: 224 x 224
- Output classes: 10
- Framework: PyTorch

### Training approach

Stage 1:
- Freeze pretrained feature extraction layers.
- Train the final classification layer.
- Optimizer: AdamW.
- Learning rate: 0.001.
- Epochs: 2.

Stage 2:
- Unfreeze the final ResNet block (layer4).
- Fine-tune layer4 and the classification layer.
- Use separate learning rates for both groups.
- Epochs: 2.

## Experimental Results

Evaluation on the held-out test set:

| Metric | Result |
|---|---:|
| Test Accuracy | 96.91% |
| Macro Precision | 97.02% |
| Macro Recall | 96.54% |
| Macro F1-score | 96.72% |

These are results from the experiment recorded in the notebook.

## Explainable AI

TerraLens uses Gradient-weighted Class Activation Mapping (Grad-CAM).

It generates heatmaps from the final convolutional layer of ResNet18
to visualize image regions that influence a prediction.

## Project Structure

```text
TerraLens/
├── TerraLens.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── models/
│   └── terralens_resnet18.pth
└── results/
    ├── confusion_matrix.png
    ├── gradcam_results.png
    └── evaluation_results.txt
```

## Running the Project

The recommended environment is Google Colab with GPU acceleration.

1. Open TerraLens.ipynb in Google Colab.
2. Select a GPU runtime.
3. Run the notebook cells in order.
4. Download the EuroSAT dataset when prompted by torchvision.
5. Train and evaluate the model.
6. Upload a satellite image to test custom predictions.

## Technologies

- Python
- PyTorch
- Torchvision
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Pillow
- Google Colab

## Limitations

- The model is trained on EuroSAT RGB imagery.
- Predictions on images from different sources may be less reliable.
- Softmax confidence does not guarantee prediction correctness.
- Grad-CAM provides approximate visual explanations, not causal proof.
- The health of the model has not been evaluated on a separate external
  satellite dataset.

## Future Improvements

- Evaluate on additional satellite image datasets.
- Experiment with Vision Transformers.
- Improve performance on visually similar land-cover categories.
- Develop an interactive web interface.
- Add geospatial image analysis.

## License

This project is released under the MIT License.
