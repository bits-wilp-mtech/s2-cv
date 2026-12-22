# Code guide: EuroSAT urban vs non-urban notebook

This guide explains what the notebook `urban_nonurban_eurosat.ipynb` does, section by section, and the ideas it relies on. It is for understanding the code. It is not the report, and it does not contain the analysis the assignment asks you to write.

---

## 1. The big picture in one paragraph

The notebook takes satellite photos of land (EuroSAT, 64 x 64 pixels, 10 land-cover types). It groups them into two classes: **urban** (Residential, Industrial, Highway) and **non-urban** (the other seven). It then trains a neural network that has already learned to recognise pictures from ImageNet, adapts its final layer to the two new classes, and measures how often it is right on images it has never seen. Then it changes one thing and measures again, and it compares several pretrained models using only the validation set.

Three words come up everywhere:

- **Train set**: images the model learns from.
- **Validation set**: images used to watch training and to choose between models. The model is not trained on these.
- **Test set**: images used once, at the end, to report the final result. Looking at test results and then changing the model is cheating, because the test set stops being a fair measure.

---

## 2. Concepts you need

### Pretrained model and transfer learning
A ResNet-18 model has about 11 million numbers (weights). Someone already trained it on ImageNet, a collection of about 1.2 million ordinary photos. Its early layers learned general patterns (edges, textures, shapes). We reuse those weights rather than starting from random numbers. This is called **transfer learning**. The assignment requires pretrained weights.

### Frozen and unfrozen layers
- **Frozen** means the weights are fixed. Training does not change them.
- **Trainable** means training adjusts them.

The baseline freezes the whole network except the new final layer. The controlled change also unfreezes `layer4`, the last block of ResNet-18.

### The head
The head is the final layer that turns the network's features into scores for each class. ImageNet's head has 1,000 outputs (one per ImageNet class). We throw it away and put in a new one with **2 outputs**: non-urban and urban. The new head starts with random weights, so it has to be learned.

### Epoch, batch and loss
- **Batch**: a group of images processed together (here 64). Weights are updated once per batch.
- **Epoch**: one full pass through the training set. Here we do 4.
- **Loss**: a single number that says how wrong the model is. Training tries to make it smaller. The loss used is cross-entropy, which is standard for classification.
- **Optimiser (AdamW)**: the rule that decides how to change the weights after each batch. The **learning rate** (1e-3) controls the size of each change. Too large and training is unstable. Too small and it is slow.

### Accuracy, precision, recall, F1
For a yes/no decision, four counts matter:

| | Predicted urban | Predicted non-urban |
|---|---|---|
| **Actually urban** | true positive | false negative |
| **Actually non-urban** | false positive | true negative |

- **Accuracy** = correct / all. Easy to read, but it can mislead when one class is rare.
- **Precision** (for urban) = of the images called urban, how many really are.
- **Recall** (for urban) = of the real urban images, how many were found.
- **F1** = a single number that balances precision and recall.

In the test set, 70% of images are non-urban. A model that always says "non-urban" scores 70% accuracy but finds **no** urban images. That is why the notebook reports urban recall and F1 next to accuracy.

### Confusion matrix
A 2 x 2 table of the four counts above, drawn as a heat map. It shows *which* mistakes the model makes.

### Seeds and reproducibility
A "seed" starts the random number generator at a fixed point. With the same seed, the same images are shuffled in the same order and the weights start the same way. The notebook runs three seeds per condition, so you can see how much the result moves from run to run. The assignment asks for this spread, not just the best run.

### Stratified split
"Stratified" means each part (train, validation, test) keeps the same share of urban and non-urban images as the pool it came from.

### Leakage
Leakage means information from the test set reaches training, directly or indirectly. The notebook has two kinds:

1. **Same file in two sets.** The notebook checks this and stops if it happens.
2. **Same place in two sets.** Patches cut from the same satellite image can look alike. The RGB files used here have no location data, so the notebook cannot group them by place. This risk is disclosed in section 2 of the notebook. It is not solved.

---

## 3. Walkthrough of the notebook, section by section

### Header
Title, course, group number, member names, and the AI-assistance line. These are for the group to keep accurate.

### Notes on configuration
A short list of the settings and what they mean. Read this first. It also explains why the controlled change is fixed before test results are seen.

### Imports
Loads the libraries:
- `torch` and `torchvision`: the neural-network library and its pretrained models.
- `numpy` and `pandas`: arrays and tables.
- `PIL`: opens image files.
- `sklearn`: splitting the data and computing metrics.
- `matplotlib` and `seaborn`: plots.

### Run settings
Every number that controls a run: seeds, batch size, number of epochs, learning rate, image size, and the image cap (1,500). Changing one of these changes the experiment, so it has to apply to every condition.

### Controlled change and candidate models
- `CHANGES` defines the two options for the one controlled change. Only one is run at a time.
- `CONTROLLED_CHANGE` picks which one.
- `CANDIDATE_BACKBONES` lists the pretrained models compared in the model search.

### Labels
`LABEL_MAPPING` turns the 10 original classes into 2. `CLASS_TO_BINARY` is the lookup table built from it. Edit only this mapping if the definition of urban changes.

### Paths
`DATA_DIR` is a folder called `data` next to the notebook. Images, downloaded files and results go there.

### Section 2: Data download and checks
- `download_eurosat_rgb` downloads the 95 MB zip from Zenodo, unpacks it into a temporary folder, and moves the 10 class folders into place. It downloads only when needed, and it never overwrites a folder that is already there.
- The next cell checks that all 10 class folders exist, counts the images (27,000 expected), and prints the repository's licence.

### Section 3: The split
This is where the 1,500 images are chosen and divided.

1. **Pool.** 150 random images from each of the 10 original classes, so 1,500 in total. The random choice uses the seed, so it is the same every run.
2. **Split.** 30% of the pool is held out as the **test** set (450 images). The remaining 70% is split again: 80% **train** and 20% **validation**.
3. **Balance the training set.** The pool has about 3 urban images for every 7 non-urban ones, so the training set would be lopsided. The notebook adds 336 extra urban images from outside the pool to train. The validation and test sets are never changed by this step, so the 30% urban share in them stays as it is.
4. **Check.** Every file must belong to exactly one split. The notebook asserts this.

### Section 3 (continued): Preprocessing
- `make_transform` resizes every image to 224 x 224, converts it to numbers, and normalises it with the ImageNet means and standard deviations. The pretrained models expect exactly this.
- With `augment=True` it also flips and rotates training images at random. This is one of the candidate controlled changes.
- `load_rgb` opens an image file.
- `EuroSATBinaryDataset` is a small adaptor. It tells PyTorch how to get one image and its label from the table of file paths.
- `make_loader` wraps that in a loader that feeds batches to the model.

### Section 4: Baseline
- `BACKBONE_REGISTRY` lists the four pretrained models that can be used.
- `make_model` builds one of them, freezes it, and replaces its output layer with a 2-output layer. With `unfreeze_last_block=True` it also makes ResNet-18's `layer4` trainable.
- `score_loader` runs a model over a set of images, with no learning, and returns its predictions, probabilities and accuracy.
- `train_run` does one training run. For each epoch it:
  1. goes through the training images in batches, and for each batch: computes the loss, computes the gradients, and updates the trainable weights;
  2. scores the validation set and records the accuracy.
  
  Then it scores the training set once more to get the train accuracy. It returns the trained model and the history.
- `plot_curves` draws training loss and validation accuracy against epochs.
- `run_condition` runs `train_run` for each of the three seeds and prints the mean and standard deviation of the final validation accuracy.
- The baseline cell runs the frozen ResNet-18 condition.

**Why `model.eval()` everywhere.** ResNet-18 has layers called BatchNorm that behave differently while training. Keeping them in evaluation mode in every run means the only difference between the baseline and the controlled change is which weights get updated. The notebook says this in its notes.

### Section 5: Controlled change and model search
- **Controlled change.** Runs the one option chosen in `CONTROLLED_CHANGE`. This is the only change compared against the baseline.
- **Model search.** Trains each candidate backbone with the same protocol as the baseline, so only the backbone differs. ResNet-18 reuses the baseline runs. The notebook then ranks candidates by mean **validation** accuracy and selects the top one. The test set is not touched here.

  Read the lead over the runner-up against the standard deviations shown in the table. With three seeds and a 210-image validation set, a small lead is probably noise.

### Section 6: Evaluation
- `final_evaluate` scores the **test** set. This is the only place the test set is used. It records the train accuracy and test accuracy side by side, together with per-class precision, recall and F1 for both classes.
- The trivial baseline always predicts non-urban, which scores 70% accuracy and 0 urban recall. It is shown so every number has something to compare against.
- `plot_confusion` draws the confusion matrix for the first seed of each condition. The first seed is fixed in advance, so the figure is not chosen to look good.

### Section 7: Failure cases
The first eight misclassified test images for the selected model, with their true and predicted labels and the model's confidence. This is a sample for inspection, not a statistical result. Look at the pictures and note what they have in common. Interpreting them is the group's job.

### Section 8: Conclusion
A placeholder for the group's conclusions.

### Section 9: Environment
Prints the software versions and paths used, so the run can be repeated.

### Self-check
Confirms that the test set was scored exactly once for each run. It does **not** check whether the group made tuning decisions based on test results. That is a process rule, not something the code can enforce.

---

## 4. Things to be honest about in the report

These points come from the code and the assignment rules. Discuss them in your own words.

- **One controlled change.** The assignment says to change exactly one thing. The model search is a second kind of comparison: it tries several backbones. Decide with your group whether it counts as part of the controlled change or as a separate experiment, and say which in the report. Either way, say that the selection used validation data only.
- **Selection on validation, not test.** The choice of model must come from validation accuracy. The test result is reported once, for the chosen model. If the group looked at test results before choosing, the test numbers are no longer fair.
- **Small validation set.** Validation has 210 images, 63 of them urban. One image changes the accuracy by almost half a percentage point. Read the spread across seeds before trusting a ranking.
- **Learning rate.** The same learning rate (1e-3) is used for all candidates and for the layer-4 change. It may suit some models better than others. That is a fair limitation to state.
- **Place leakage.** Random splitting can put patches from the same place in train and test. Say so, and say that results may be optimistic.
- **Image licence.** The notebook prints the repository's MIT licence, which covers code. Check the licence on the Zenodo record for the images, and cite EuroSAT (Helber et al., 2019).

---

## 5. How to run the notebook

1. Open the notebook in the `assignment1` folder. The `data` folder is created next to it.
2. Run every cell from the top. Do not skip cells, and do not run the cells out of order.
3. The first run downloads about 95 MB. Training takes several minutes on a laptop GPU or CPU.
4. Results are saved in `data/output/`: plots, confusion matrices, CSVs and the list of misclassified files.
5. If you change any setting in section 1, restart the kernel and run again from the top. The self-check will fail if the test set has been scored more than once.

---

## 6. Glossary

- **Backbone**: the pretrained part of the network that turns an image into features.
- **Head**: the final layer that turns features into class scores.
- **Logits / probabilities**: raw scores from the head, and the same scores converted to values that sum to 1.
- **Overfitting**: learning the training images too closely. Training accuracy rises but validation accuracy stops improving or falls.
- **Augmentation**: making random changes (flips, rotations) to training images so the model sees more variety.
- **Normalisation**: rescaling pixel values to the range the pretrained model was trained on.
- **Stratified**: keeping the class proportions the same across splits.
- **Confidence**: the highest probability the model gives to any one class.
