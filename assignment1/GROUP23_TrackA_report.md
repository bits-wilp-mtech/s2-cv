# EuroSAT: Urban vs Non-Urban Classification (Track A)

**Course:** AIMLCZG525 Computer Vision, EC-1 Assignment 1

**Group:** 23 | **Members:** Mallineni VijayaNandini, Ardhi Vaishnavi, Jamuna K C, Karanam Veera Ajay Kumar

---

**Summary.** We classify 64 x 64 satellite patches as urban or non-urban. A frozen, ImageNet-pretrained MobileNetV3-Large with a new two-output layer reached 0.944 ± 0.009 test accuracy and 0.953 ± 0.004 urban recall (mean ± SD, 3 seeds), against 0.700 and 0.000 for a model that always answers "non-urban". Un-freezing one more block of the baseline made it worse and less stable. Most remaining errors are river patches that contain roads or buildings, and thin roads through farmland. The split could not be grouped by place, so these figures are probably optimistic.

---

## 1. Problem and track

**Decision supported.** A city planner or an infrastructure team (telecom, power, water) needs to know where built-up land is appearing. The system labels each satellite patch as urban or non-urban, so that patches flagged as urban can be sent for a person to check. Typical uses are tracking urban sprawl by comparing the same region across years, planning where to extend networks to new settlements, and spotting farmland or forest being converted to housing or industry.

**Why Track A.** The answer is one label per image, so this is image classification. Track B (detection) is not needed because nothing has to be located inside a patch. Track C (classical edges, corners and descriptors) is for matching or aligning images, and does not give a reliable way to tell land-cover types apart when textures and colours vary this much.

**Dataset reuse.** To our knowledge EuroSAT was not used in any of our labs (Lab 1 used a different photo set), and our task is a binary urban/non-urban label.

**The number the decision needs.** Urban recall: of the patches that really are urban, how many do we find? A missed urban patch is a place nobody checks.

---

## 2. Data and the split

**Source.** EuroSAT RGB (Helber et al., 2019): 27,000 patches of 64 x 64 pixels in 10 land-cover classes, cut from Sentinel-2 imagery. The JPEG release (Zenodo record 7711810) is downloaded by the notebook.

**Licence.** The Zenodo record and the GitHub repository (github.com/phelber/EuroSAT) are both under the MIT licence.

**Binary labels.** Urban: Residential, Industrial, Highway. Non-urban: the other seven classes (AnnualCrop, Forest, HerbaceousVegetation, Pasture, PermanentCrop, River, SeaLake).

**Sampling.** To keep the run short on a CPU, we drew a seeded random sample of 150 images per original class, a pool of 1,500 images (1,050 non-urban, 450 urban). The pool was split with stratification by binary label:

| Split | Images | Non-urban | Urban | Urban share |
|---|---|---|---|---|
| Train | 1,176 | 588 | 588 | 50% |
| Validation | 210 | 147 | 63 | 30% |
| Test | 450 | 315 | 135 | 30% |

The training set is balanced by adding 336 urban images (112 per urban class) taken from outside the pool. Validation and test were not touched, so they keep the real 30/70 mix. The notebook checks that no file appears in two splits.

**Leakage.** The RGB files carry no coordinates, so we cannot group patches by place or tile. Two patches from the same area can land in train and test. Our split does not control for place, so the test figures may be optimistic.

**Is the split adequate?** It is good enough to compare our models with each other, because all of them see the same split. It is not good enough to promise a particular accuracy on a new region, which is why we refuse to do that in section 8.

---

## 3. Preprocessing

Every image gets the same three steps:
1. Resize from 64 x 64 to 224 x 224.
2. Convert pixel values to numbers between 0 and 1.
3. Normalise each colour channel with the ImageNet mean and standard deviation.

| Step | What it gives the model | What it costs |
|---|---|---|
| Resize to 224 x 224 | Matches the input size the pretrained filters were trained for, so a land feature (a road, a field edge) has a similar apparent size to the objects the network learned on. | Upsampling by 3.5 times adds no information, only blur, and makes each forward pass about 12 times more expensive. |
| Scale to 0–1 | A fixed numeric range, so the network is not affected by the raw 0–255 file format. | None worth noting. |
| ImageNet normalisation | Puts the colour channels on the scale the pretrained weights expect. | It assumes EuroSAT colour statistics are close enough to ImageNet's. Satellite colour is quite different, so the match is only approximate. |

We did not use flips or rotations. A view from above has no fixed "up", so flips and 90-degree rotations would be a fair claim about this data, but we left them out to keep the baseline simple and to keep the one-change rule clean. The cost is that the model has not been taught orientation invariance.

---

## 4. Baseline

The baseline is an ImageNet-pretrained ResNet-18 with all pretrained weights frozen and a new two-output linear layer trained on top (1,026 trainable parameters). Settings: AdamW, learning rate 0.001, batch size 64, 4 epochs, no augmentation, three seeds (2026, 2027, 2028). BatchNorm layers stay in evaluation mode in every run.

**Why freeze everything.** We have 1,176 training images, and ResNet-18 has about 11 million weights. Training all of them on that little data risks overfitting, while training the 1,026 weights of the new layer is safe. A frozen network is also fast on a CPU and gives a clean reference point for the controlled change.

**When the settings were fixed.** These settings were written into the notebook before any test result was looked at, and they were not changed afterwards.

![Baseline training curves: training loss and validation accuracy per epoch, three seeds](data/output/baseline_training_curves.png)

*Figure 1. Baseline training curves, three seeds. Validation accuracy after 4 epochs: 0.929 ± 0.010 (mean ± SD).*

---

## 5. Controlled change and model search

**Controlled change.** We change exactly one thing: the last residual stage of ResNet-18 (layer4) is also trained. Split, seeds, optimiser, learning rate, batch size and epochs are identical to the baseline. Trainable parameters rise from 1,026 to 8,394,754.

**Model search.** Four pretrained backbones were trained with the baseline recipe (frozen, new head) and ranked by mean validation accuracy. The test set was not used in this step.

| Backbone (frozen) | Validation accuracy (mean ± SD, 3 seeds) |
|---|---|
| MobileNetV3-Large | 0.956 ± 0.003 |
| EfficientNet-B0 | 0.948 ± 0.000 |
| ResNet-18 | 0.929 ± 0.010 |
| ResNet-50 | 0.925 ± 0.005 |

MobileNetV3-Large was selected. Its lead over EfficientNet-B0 is 0.008, which is less than two validation images (one image is 0.0048).

![Model search on validation data](data/output/report_fig2_model_search.png)

*Figure 2. Validation accuracy of the four backbones, mean and SD over three seeds. The test set was not used.*

**Controlled change result (test set, mean ± SD over 3 seeds).** Test accuracy 0.861 ± 0.039 with layer4 un-frozen, against 0.925 ± 0.008 for the baseline. Validation accuracy tells the same story: 0.900 ± 0.013 against 0.929 ± 0.010.

**What the difference means.** The change made things worse. The gap in test accuracy (0.064) is about eight times the baseline's seed spread, and all three un-frozen runs (0.838, 0.840, 0.907) scored below all three baseline runs (0.916 to 0.931), so we do not think this is seed noise. Urban precision fell from 0.834 to 0.703 while recall rose slightly, which means the un-frozen model called too many patches urban. Training was also unsteady: validation accuracy dropped to 0.58–0.69 in an early epoch for all three seeds (see the notebook output), and training accuracy ended lower than the baseline's (0.899 against 0.929), so it is under-trained and unstable, not overfitted. Our guess is that a learning rate of 0.001 is too high for pretrained layers, but we did not test that, so it is a guess.

**The model search and the one-change rule.** The brief asks for one controlled change. We treat the model search as a separate model-selection step. The controlled change (ResNet-18 vs ResNet-18 with layer4 un-frozen) is the only comparison we present as a one-change experiment. The search compares four different backbones, so it is not one change, and we do not claim it as one. It was decided on validation accuracy only.

**How large a difference counts as real?** The validation set has 210 images, so one image is 0.0048 of accuracy, and the standard error at 0.93 is about 0.018 (a 95% interval of roughly ± 0.035). Differences below about 0.03 on the validation set cannot be told apart from noise. By that standard MobileNetV3 and EfficientNet-B0 are effectively tied, and MobileNetV3 vs ResNet-18 (0.027) is borderline. Only the layer4 result clears the bar, and it does so on the larger test set (standard error about 0.012).

---

## 6. Evaluation

**Metrics.** Accuracy on train and test; per-class precision, recall and F1; a confusion matrix. The decision-relevant number is urban recall. Urban precision and F1 are reported too.

**Results on the test set (450 images, mean ± SD over 3 seeds).**

| Run | Train acc | Test acc | Urban precision | Urban recall | Urban F1 |
|---|---|---|---|---|---|
| Trivial (always non-urban) | – | 0.700 | 0.000 | 0.000 | 0.000 |
| Baseline, frozen ResNet-18 | 0.929 ± 0.004 | 0.925 ± 0.008 | 0.834 ± 0.024 | 0.938 ± 0.011 | 0.883 ± 0.011 |
| Controlled change, + layer4 | 0.899 ± 0.008 | 0.861 ± 0.039 | 0.703 ± 0.088 | 0.965 ± 0.047 | 0.809 ± 0.039 |
| Selected, MobileNetV3-Large | 0.964 ± 0.002 | 0.944 ± 0.009 | 0.872 ± 0.021 | 0.953 ± 0.004 | 0.910 ± 0.013 |

The test set was scored once for each reported run, after all choices were made.

![Test results with seed spread](data/output/report_fig1_test_results.png)

*Figure 3. Test accuracy, urban recall and urban F1 for the trivial baseline and the three reported runs. Bars are means over three seeds, error bars are SD.*

**Confusion matrix, selected model, seed 2026 (test set).**

![Confusion matrix, selected model](data/output/selected_mobilenet_v3_large_confusion_matrix.png)

*Figure 4. Confusion matrix of the selected model on the test set, first seed (fixed in advance, not the best seed).*

**Which number does the decision need?** Urban recall, because the purpose is to find built-up land. The selected model finds 95.3% of urban patches (0.953 ± 0.004). The price is urban precision of 0.872, so about one in eight patches it flags as urban is not.

**What the trivial baseline shows.** Always answering "non-urban" scores 0.700 accuracy, yet finds none of the urban patches (recall 0.000). Accuracy rewards the common class, so a 0.70 looks respectable while the system does nothing useful. That is why the table carries recall and F1 beside accuracy, and why a model should be judged by how far it moves past 0.70 accuracy and 0.00 recall, not by the accuracy alone.

**Train against test.** The baseline shows almost no gap (0.929 vs 0.925). The selected model has a small gap (0.964 vs 0.944), a bit of overfitting but not much. The layer4 run has low accuracy on both (0.899 vs 0.861), which points to unstable training and not to memorising the training set.

---

## 7. Failure analysis

For the selected model (seed 2026) there are 23 errors out of 450 test images: 17 false alarms (non-urban called urban) and 6 missed urban patches. Figure 5 shows the first eight in file order. That is not a random sample of the errors, so we also counted all 23 by original class (below).

![First eight misclassified test images, selected model](data/output/failure_cases_grid.png)

*Figure 5. The first eight misclassified test images, selected model, seed 2026. Numbers in brackets are the model's probability for its (wrong) prediction.*

| Original class | Test images | Errors | Error rate |
|---|---|---|---|
| River | 44 | 12 | 0.27 |
| Highway | 37 | 4 | 0.11 |
| PermanentCrop | 48 | 4 | 0.08 |
| Industrial | 55 | 1 | 0.02 |
| Residential | 43 | 1 | 0.02 |
| HerbaceousVegetation | 44 | 1 | 0.02 |
| Other four classes | 179 | 0 | 0.00 |

The full list of 23 errors is in `data/output/misclassified_test_filenames.csv`.

**Pattern in the eight shown.** Six of the eight contain a thin, straight feature (a road or track) running through fields or bare ground: four Highway patches missed as non-urban, one HerbaceousVegetation patch with dirt tracks, and one PermanentCrop patch with a road. In the four Highway misses the road covers only a narrow strip of a mostly green or brown patch, and the model puts 0.53 to 0.82 on "non-urban". This suggests the model relies on large built-up areas and has trouble with narrow roads, and it is the same cue that makes a track through bare land look urban. It does not show that thin roads are the cause. We looked at eight images, picked by file order, and did not test the idea (for example, by masking the road).

**The River class.** None of the first eight are River, because file order is alphabetical and the eight run out at PermanentCrop. But across all 23 errors River is the largest group: 12 of 23, all false alarms, which is 27% of the 44 river test images. So this is a pattern across the failures and not a feature of the eight pictures. Looking at the 12 river patches, most have an embankment, road, houses or an industrial yard beside the water (some are a river running next to a town). The patch label says "River", but part of the picture really is built-up. So some of these errors are arguably label ambiguity as much as model error. The model's confidence on these 12 is low to moderate (0.51 to 0.77).

---

## 8. Conclusion

**What we would deploy.** The frozen MobileNetV3-Large, as a screening tool: it flags patches that are probably urban for a person to confirm. It had the best validation accuracy (chosen before the test set was scored), it is cheap to run, and it found about 95% of the urban test patches. We would not use it to make the final call alone, because about one in eight flagged patches is a false alarm.

**A number we would refuse to promise.** The test accuracy of about 94%, and likewise the urban recall of about 95%, on new regions. Our split could not separate patches by place, all the images come from one dataset, and the seed spread understates the uncertainty (see below). Performance on a new area could be lower, and we have no evidence about how much.

**Limitations.**
- Random split with no grouping by place. Results may be optimistic.
- Small validation set (210 images, 63 urban). Differences under about 0.03 are within noise, so MobileNetV3 and EfficientNet-B0 cannot be separated with confidence.
- With a frozen backbone, the seed only changes the new layer's start and the batch order, so the seed spread is small and probably understates the real uncertainty.
- Model selection and the controlled change both used validation data. The test set was scored once per reported run.
- The learning rate (0.001) was the same for every candidate and was not tuned for each one. The layer4 result in particular may depend on it.
- The 1,500-image cap, chosen to run on a CPU or free GPU, limits how far the results generalise.
- Training-set balancing used 336 extra urban images from outside the pool. They are separate files from validation and test, but, like everything else, they could come from the same places.

---

## Declaration
**AI assistance:** ChatGPT was used to write the first version of the code, to help fix errors, and at the end to check the report for formatting and grammar. It was also used in the final stage to simplify the notebook, make its printed output easier to read, and draft the report text from the results. The group is responsible for the final code, numbers and conclusions.
