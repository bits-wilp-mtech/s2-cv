# EuroSAT: Urban vs Non-Urban Classification (Track A)

**Course:** AIMLCZG525 Computer Vision, EC-1 Assignment 1
**Group:** 23
**Members:** Mallineni VijayaNandini, Ardhi Vaishnavi, Jamuna K C, Karanam Veera Ajay Kumar

**AI assistance:** [GROUP: state the tool and the tasks it was used for, e.g. code debugging and documentation. Confirm that the problem, the analysis and the conclusions are the group's own.]


---

## 1. Problem and track

**Decision supported.** Using the EuroSAT dataset to classify satellite imagery into urban vs. non-urban categories creates a foundational land-cover mapping tool with applications across city planning, environmental monitoring, and infrastructure management.


Key Applications & Use Cases

• Urban Sprawl & Growth Tracking: Comparing classifications of the same region across different years helps city planners measure how fast cities are expanding into surrounding farmland or forests, identifying areas of rapid or unplanned development.
• Infrastructure & Utility Planning: Telecom companies, power grids, and municipal water boards can automatically map newly built settlements to plan where to extend cellular coverage, electricity lines, and road networks.
• Deforestation & Agricultural Loss Monitoring: Environmental agencies and agricultural boards can detect when protected forests or fertile croplands are being cleared and converted into industrial zones or housing developments.

And in many more areas like Disaster Risk & Impact Assessment, Population & Economic Estimation etc.,
**Why Track A.** THis task is an image classification problem (Track A) and not  Track B (object detection) and Track C (classical features and geometry)


---

## 2. Data and the split

**Source.** EuroSAT RGB (Helber et al., 2019): 27,000 image patches of 64 × 64 pixels, in 10 land-cover classes, cut from Sentinel-2 satellite imagery. The JPEG release (Zenodo record 7711810) was downloaded by the notebook's data step.

**Licence.** The source repository (github.com/phelber/EuroSAT) is under the MIT licence. [GROUP: confirm the licence of the image release on the Zenodo record and cite it here.]

**Binary labels.** The urban class is Residential, Industrial and Highway. The non-urban class is the other seven EuroSAT classes.

**Sampling.** From the 27,000 images, we drew a seeded random sample of 150 images per original class, giving a pool of 1,500 images (1,050 non-urban, 450 urban). The pool was split as follows, with stratification by binary label:

| Split | Images | Non-urban | Urban | Urban share |
|---|---|---|---|---|
| Train | 1,176 | 588 | 588 | 50% |
| Validation | 210 | 147 | 63 | 30% |
| Test | 450 | 315 | 135 | 30% |

The training set is balanced by adding 336 urban images (112 per urban class) drawn from outside the pool. No validation or test image was changed by this step. The notebook checks that no file appears in two splits.

**Leakage.** The RGB files carry no geographic coordinates, so the notebook cannot group patches by location or tile. Patches from the same place can therefore appear in both train and test. This split does not control for place, and the results may be optimistic.

**[GROUP WRITES]** One or two sentences on whether the split choice is adequate for the decision, given the leakage above.

---

## 3. Preprocessing

The same pipeline is applied to every image:
1. Resize from 64 × 64 to 224 × 224 pixels, the input size the pretrained models expect.
2. Convert pixel values to numbers between 0 and 1.
3. Normalise each colour channel with the ImageNet mean and standard deviation.

Training runs also use an optional augmentation step, which is not active in the reported baseline: random horizontal and vertical flips, and a random rotation of 0°, 90°, 180° or 270°.

**[GROUP WRITES]** For each step above, state what invariance it gives the model and what it costs. The brief requires each choice to be justified as a claim about the data.

---

## 4. Baseline

The baseline is an ImageNet-pretrained ResNet-18. All of its pretrained weights are frozen. A new two-output linear layer is trained on top. Settings: AdamW, learning rate 0.001, batch size 64, 4 epochs, no augmentation, three training seeds (2026, 2027, 2028). BatchNorm layers stay in evaluation mode in every run.

**[GROUP WRITES]**
- Why freeze the whole backbone for the baseline?
- Confirm and state when these settings were fixed. Only write this if it is true for your group.

![Baseline training curves: training loss and validation accuracy per epoch, three seeds](data/output/baseline_training_curves.png)

*Figure 1. Baseline training curves, three seeds. Validation accuracy after 4 epochs: 0.930 ± 0.010 (mean ± SD).*

---

## 5. Controlled change and model search

**Controlled change.** We change exactly one thing: the last residual stage of ResNet-18 (layer4) is un-frozen and trained, with everything else as in the baseline. Trainable parameters rise from 1,026 (baseline) to 8,394,754.

**Model search.** Four pretrained backbones were trained with the baseline protocol, frozen with a new head: ResNet-18, ResNet-50, EfficientNet-B0 and MobileNetV3-Large. They were ranked by mean validation accuracy. The test set was not used in this step.

| Backbone (frozen) | Validation accuracy (mean ± SD, 3 seeds) |
|---|---|
| MobileNetV3-Large | 0.956 ± 0.003 |
| EfficientNet-B0 | 0.948 ± 0.005 |
| ResNet-18 | 0.930 ± 0.010 |
| ResNet-50 | 0.925 ± 0.010 |

MobileNetV3-Large was selected. Its lead over EfficientNet-B0 is 0.008.

![Model search on validation data](data/output/report_fig2_model_search.png)

*Figure 2. Validation accuracy of the four backbones, mean and SD over three seeds. The test set was not used.*

**Controlled change result (test set, mean ± SD over 3 seeds).** Test accuracy 0.894 ± 0.041, compared with 0.923 ± 0.003 for the baseline.

**[GROUP WRITES]**
- Both numbers are reported above. Interpret the difference in your own words. Is it larger than the seed spread?
- The model search is a second comparison, beyond the one controlled change. State how the group treats it against the brief's one-change rule.
- The validation set has 210 images (63 urban). How large a difference is needed before it is distinguishable from noise?

---

## 6. Evaluation

**Metrics.** Accuracy on train and test; per-class precision, recall and F1 for each class; a confusion matrix. The decision-relevant number is urban recall: how many real urban images are found. Urban precision and F1 are also reported.

**Results on the test set (450 images, mean ± SD over 3 seeds).**

| Run | Train acc | Test acc | Urban precision | Urban recall | Urban F1 |
|---|---|---|---|---|---|
| Trivial (always non-urban) | – | 0.700 | 0.000 | 0.000 | 0.000 |
| Baseline, frozen ResNet-18 | 0.930 ± 0.003 | 0.923 ± 0.003 | 0.825 ± 0.006 | 0.943 ± 0.004 | 0.880 ± 0.005 |
| Controlled change, + layer4 | 0.893 ± 0.040 | 0.894 ± 0.041 | 0.792 ± 0.125 | 0.921 ± 0.105 | 0.842 ± 0.043 |
| Selected, MobileNetV3-Large | 0.962 ± 0.003 | 0.940 ± 0.002 | 0.860 ± 0.005 | 0.956 ± 0.007 | 0.905 ± 0.004 |

The test set was scored once for each reported run, after all choices were made.

![Test results with seed spread](data/output/report_fig1_test_results.png)

*Figure 3. Test accuracy, urban recall and urban F1 for the trivial baseline and the three reported runs. Bars are means over three seeds, error bars are SD.*

**Confusion matrix, selected model, seed 2026 (test set).**

![Confusion matrix, selected model](data/output/selected_mobilenet_v3_large_confusion_matrix.png)

*Figure 4. Confusion matrix of the selected model on the test set, first seed.*

**[GROUP WRITES]**
- Which single number does the decision need? Why?
- The trivial baseline scores 0.700 accuracy and 0 urban recall. What does this show about accuracy as a measure here?
- Training and test accuracy are reported side by side. What do they show?

---

## 7. Failure analysis

The notebook saves the misclassified test images for the selected model. There are 27 errors out of 450 images (seed 2026). Figure 5 shows the first eight in file order. This is not a random sample of errors.

![First eight misclassified test images, selected model](data/output/failure_cases_grid.png)

*Figure 5. The first eight misclassified test images, selected model, seed 2026.*

| True class | Predicted | Original EuroSAT class | Model confidence |
|---|---|---|---|
| non_urban | urban | River | 0.57 |
| urban | non_urban | Highway | 0.76 |
| non_urban | urban | River | 0.54 |
| non_urban | urban | AnnualCrop | 0.53 |
| urban | non_urban | Industrial | 0.69 |
| non_urban | urban | PermanentCrop | 0.70 |
| non_urban | urban | River | 0.81 |
| non_urban | urban | HerbaceousVegetation | 0.54 |

Confidence is the probability the model gave to its (wrong) prediction. The full list of 27 errors is in `data/output/misclassified_test_filenames.csv`.

**[GROUP WRITES]**
- Look at the images. Name a pattern that at least five of the failures share, and say what the pattern does and does not show.
- Which errors involve the River class? Is that a pattern across the failures, or a feature of these eight images?
- Note that the examples are the first eight in file order, not a random sample.

---

## 8. Conclusion

**[GROUP WRITES]**
- What would you deploy, and why?
- Name one number you would refuse to promise, and explain why.

**Limitations (factual; discuss in your own words).**
- Random split with no grouping by place. Results may be optimistic.
- Small validation set (210 images, 63 urban). Differences under about 0.01 are within seed noise.
- Model selection and the controlled change both use validation data. The test set was scored once.
- The learning rate (0.001) was the same for every candidate. It was not tuned for each one.
- The 1,500-image cap, chosen to fit a free GPU or a CPU, limits how far the results generalise.

---

## Declaration

[GROUP: complete the AI-assistance declaration at the top of this report to match what was actually done.]
