# Facts sheet for the report

Every number here is copied from the saved outputs of the final notebook run (`data/output/` and the printed cells). It contains no interpretation. Cite these numbers in your own words and check each one against the notebook before submitting.

Source files: `data/output/model_comparison_test.csv` (test summary), `data/output/misclassified_test_filenames.csv` (failures), and the printed cells of the notebook.

Note: `data/output/` also contains `controlled_change_*` files from an earlier run. Do not cite them. They are from a run that used a different configuration.

## Data

| Item | Value | Source in notebook |
|---|---|---|
| Dataset | EuroSAT RGB (Helber et al., 2019), Zenodo record 7711810 | Section 2 |
| Images available | 27,000 (10 folders) | "Local image count" |
| Repository licence | MIT (code licence, printed from GitHub) | "Repository licence file" |
| Pool size | 1,500 (150 per original class) | Section 3, pool cell |
| Pool counts | non_urban 1,050, urban 450 | Section 3 |
| Test set | 450 (non_urban 315, urban 135) | Split printout |
| Validation set | 210 (non_urban 147, urban 63) | Split printout |
| Train set | 1,176 (non_urban 588, urban 588) | Split printout |
| Urban images added to train | 336 (112 per urban class), taken from outside the pool | "Training additions by original class" |
| Split | random, stratified, seed 2026; place/tile not controlled | "Split mode" |

## Setup

| Item | Value |
|---|---|
| Training seeds | 2026, 2027, 2028 |
| Epochs | 4 |
| Optimiser | AdamW, learning rate 0.001 |
| Batch size | 64 |
| Input size | 224 x 224 |
| Device | mps (Apple GPU) |
| Software | torch 2.16.0, torchvision 0.29.2, scikit-learn 1.10.0 (check the printed "Environment" cell for the exact values of this run) |

## Baseline and controlled change (test set; mean +/- SD over 3 seeds)

| Run | Train acc | Test acc | Urban precision | Urban recall | Urban F1 | Non-urban F1 |
|---|---|---|---|---|---|---|
| Baseline: frozen ResNet-18 | 0.930 +/- 0.003 | 0.923 +/- 0.003 | 0.825 +/- 0.006 | 0.943 +/- 0.004 | 0.880 +/- 0.005 | 0.943 +/- 0.003 |
| Controlled change: unfreeze layer4 | 0.893 +/- 0.040 | 0.894 +/- 0.041 | 0.792 +/- 0.125 | 0.921 +/- 0.105 | 0.842 +/- 0.043 | 0.920 +/- 0.036 |

Validation accuracy after the last epoch (mean +/- SD, 3 seeds):
- Baseline: 0.930 +/- 0.010
- Controlled change: 0.919 +/- 0.030

## Model search (validation accuracy only)

| Backbone (frozen, new head) | Validation accuracy (mean +/- SD) |
|---|---|
| MobileNetV3-Large | 0.956 +/- 0.003 |
| EfficientNet-B0 | 0.948 +/- 0.005 |
| ResNet-18 | 0.930 +/- 0.010 |
| ResNet-50 | 0.925 +/- 0.010 |

- Selected: MobileNetV3-Large (highest mean validation accuracy).
- Lead over runner-up (EfficientNet-B0): 0.008.

## Selected model on test (scored once)

| Run | Train acc | Test acc | Urban precision | Urban recall | Urban F1 | Non-urban F1 |
|---|---|---|---|---|---|---|
| MobileNetV3-Large (frozen) | 0.962 +/- 0.003 | 0.940 +/- 0.002 | 0.860 +/- 0.005 | 0.956 +/- 0.007 | 0.905 +/- 0.004 | 0.956 +/- 0.002 |

## Trivial baseline (always predict non_urban, test set)

- Test accuracy: 0.700
- Urban recall: 0.000
- Urban F1: 0.000

## Failure analysis

- Misclassified test images for the selected model, seed 2026: 27 of 450.
- The notebook shows the first eight of these, in file order. They are not a random sample.
- Full list with true label, predicted label and confidence: `misclassified_test_filenames.csv`.

## Figures produced (in `data/output/`)

| File | Shows | Brief section |
|---|---|---|
| `baseline_training_curves.png` | Training loss and validation accuracy per epoch, baseline | 4, 6 |
| `controlled_unfreeze_last_block_training_curves.png` | The same for the controlled change | 5 |
| `candidate_resnet50_training_curves.png`, `candidate_efficientnet_b0_training_curves.png`, `candidate_mobilenet_v3_large_training_curves.png` | The same for each candidate in the model search | 5 |
| `baseline_confusion_matrix.png` | Test confusion matrix, baseline, seed 2026 | 6 |
| `controlled_unfreeze_last_block_confusion_matrix.png` | Test confusion matrix, controlled change, seed 2026 | 6 |
| `selected_mobilenet_v3_large_confusion_matrix.png` | Test confusion matrix, selected model, seed 2026 | 6 |
| `failure_cases_grid.png` | The first eight misclassified test images, selected model | 7 |

## Tables saved as CSV

| File | Contents |
|---|---|
| `model_comparison_test.csv` | Test summary for the three reported runs (mean and SD) |
| `misclassified_test_filenames.csv` | Failure list for the selected model |
