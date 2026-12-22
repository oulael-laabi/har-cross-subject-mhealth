# §1 Task objective — draft (team)

## 1.1 Context

Human activity recognition (HAR) from body-worn sensors underlies many health
applications: monitoring physical activity, following rehabilitation, detecting
inactivity in elderly people. Such a system is trained on recordings from a small
group of volunteers and then used by **people it has never seen**. A reported score
is useful only if it estimates the performance for those new users.

This is where many HAR studies go wrong. The signal is cut into short windows,
and the windows are then shuffled and split at random. Windows of the same person,
which often overlap, end up in both the training and the test set. The model is then
tested on people it already knows, and the score looks almost perfect.

## 1.2 Objective

Subject 15 asks us to measure **how the way data are split and validated changes
the estimated performance of a HAR system on unseen people**, and to recommend an
evaluation protocol. As the project guidelines require, the goal is not the highest
score: the goal is a preprocessing and evaluation pipeline whose every choice is
justified and analyzed.

We use the **MHEALTH** dataset (UCI): 10 subjects wearing three sensor units
(chest, left ankle, right lower arm; 23 channels at 50 Hz) while performing
12 scripted activities. The task is multiclass classification: predict the
activity of each 2.56-second window from 161 statistical features, with
classical classifiers from the course (kNN, logistic regression, SVM, random
forest, LDA, QDA).

## 1.3 Questions

1. **Splitting** — how far apart are the scores of random and stratified window-level
   splits, a temporal split, a subject hold-out and Leave-One-Subject-Out (LOSO)
   cross-validation? (§4)
2. **Preprocessing leakage** — how much do overlapping windows and normalization
   fitted on all the data inflate the score? (§2)
3. **Tuning leakage** — how much does choosing hyperparameters on the test person
   inflate the score? (§3)
4. **Protocol** — which evaluation should be reported for a general-purpose system
   (new users) and for a personalized one (the user provides labelled data)? (§3.4)

## 1.4 Summary of the findings

The split matters much more than the model. Every window-level split reports a
macro F1 of 0.996–1.000 for every model, whereas LOSO gives 0.902–0.956, with some
people as low as 0.70 (kNN). The main leak is **having the same person in training
and test**. Overlap, global normalization and tuning on the test person add at most
1.4 points. The final model, a logistic regression (C = 1), reaches **0.955 ± 0.044
in LOSO**.

The rest of the report follows the guidelines: preprocessing (§2), models and
hyperparameters (§3), evaluation and results (§4), limitations and future work (§5).
