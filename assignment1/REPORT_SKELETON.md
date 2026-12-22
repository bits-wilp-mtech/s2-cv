# Report skeleton (4 pages maximum)

This is an outline only. It lists what the brief requires in each section, and which figure or table supports it. Write every sentence yourself, in your group's own words, and use `REPORT_FACTS.md` for the numbers. Declare AI use as the brief requires.

Target: at most four pages, one figure per claim, readable without opening the notebook.

---

## 1. Problem and track (about 0.5 page)

Brief requires:
- The decision the system supports, and who makes it.
- Why Track A (classification) and not Track B (detection) or Track C (classical features).
- Whether a lab dataset is reused. The brief forbids reusing a lab dataset with its lab task.

Figure: none.

## 2. Data (about 0.5 page)

Brief requires:
- Source, licence and size of the data.
- How the data were split, and why.
- A statement of what the split does not control. The RGB files have no location data, so place or tile leakage cannot be ruled out.

Figure or table: a table of set sizes and class counts (from `REPORT_FACTS.md`, Data section).

## 3. Preprocessing (about 0.5 page)

Brief requires:
- Every preprocessing choice, with the invariance it buys and what it costs.
- Explain each choice as a claim about the data.

Figure: none required. Optional: one example image.

## 4. Baseline, committed before tuning (about 0.5 page)

Brief requires:
- The pretrained model and what was frozen.
- Why the freeze and the settings were chosen.
- That the settings were committed before results were viewed. Only state this if it is true for your group.

Figure: `baseline_training_curves.png`.

## 5. One controlled change, and the model search (about 0.75 page)

Brief requires:
- Exactly one change, rerun with identical settings, with both numbers reported.
- The model search is a second comparison. State how your group treats it against the one-change rule.
- State that model selection used validation accuracy only.
- Report the seed spread, not only the best run.

Figures: `controlled_unfreeze_last_block_training_curves.png`; one candidate curve or a summary of the search.
Table: the model-search table (from `REPORT_FACTS.md`).

## 6. Evaluation (about 0.75 page)

Brief requires:
- Accuracy, per-class precision, recall and F1, and a confusion matrix.
- Training and test figures together, and what accuracy hides when a class is rare.
- The one number your decision needs, and the trivial baseline's value on it.
- That the test set was used once, for the final result.

Figures: `baseline_confusion_matrix.png`; `selected_mobilenet_v3_large_confusion_matrix.png`.
Table: the baseline, controlled-change and selected-model results with spread, and the trivial baseline row.

## 7. Failure analysis (about 0.5 page)

Brief requires:
- At least five real failures, examined.
- A pattern you name, and what the pattern does and does not show.
- The brief warns that the displayed examples are not a random sample; say so.

Figure: `failure_cases_grid.png`.

## 8. Conclusion (about 0.25 page)

Brief requires:
- What you would deploy.
- One number you would refuse to promise, and why.

Figure: none.

## Limitations (include in section 8 or as a short paragraph)

Points the brief and the notebook make explicit. Address each one in your own words:
- Random split with no place grouping.
- Small validation set (210 images), so small differences are within noise.
- Model selection and the controlled change both use the validation set. The test set is scored once.
- The learning rate was fixed at 0.001 for every candidate and was not tuned for each one.

## Checklist before submission

- [ ] Every number matches `REPORT_FACTS.md` and the notebook output.
- [ ] No figure is used without a sentence that refers to it.
- [ ] No claim is made without a number or figure behind it.
- [ ] Length is at most four pages when exported to PDF.
- [ ] The report reads on its own, without the notebook.
- [ ] AI use is declared, and the notebook's AI-usage section is filled in.
- [ ] Group number and member details are correct.
