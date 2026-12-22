# §5 Limitations and future work — draft (team)

## 5.1 Limitations

- **Only 10 people.** LOSO gives 10 scores, so the standard deviation (± 0.044) is
  itself uncertain. The three best models differ by less than 0.002, far below this
  spread: we cannot claim that one of them is better. Ten healthy volunteers do not
  represent the population a health application targets (elderly people, patients,
  other body types).
- **A single scripted session per person.** Each activity is performed once, for
  about one minute, in a fixed order, with sensors placed by the experimenters. The
  personalized results (0.975–1.000, §3.3) train and test on the same session, so
  they are optimistic for a user who wears the device on another day, with slightly
  different sensor placement.
- **The transition class is removed.** We drop label 0 (72 % of the recording). A
  real system receives a continuous stream that also contains transitions and
  unknown activities, which our model would force into one of the 12 classes.
- **Hand-crafted time-domain features only.** The 7 statistics describe posture and
  movement intensity but not rhythm. The main remaining error is jogging vs running:
  21 % of jogging windows are predicted as running in LOSO, and every jogging window
  of subject 6. These two activities differ mostly in step frequency.
- **Correlated features.** 223 feature pairs have |r| > 0.9 (Exp D). This makes
  unregularized QDA impossible to fit and makes the random forest's impurity
  importance only descriptive.
- **Model selection on the outer LOSO scores.** The final model is chosen by
  comparing LOSO results, a mild selection effect of the same kind as tuning on the
  test set. It is negligible here because the candidates are tied.

## 5.2 Future work

1. **Frequency-domain features** (dominant frequency, spectral energy per band,
   e.g. from an FFT of each window) to capture cadence and separate jogging from
   running.
2. **Reduce the redundancy.** The |r| > 0.95 filter keeps the same score with
   111 features instead of 161 (Exp D); the lighter model would suit an embedded
   device. Measure feature importance by permutation inside LOSO, which directly
   tests generalization to new people.
3. **Reduce the gap between people.** Normalize each person's signals with a short
   calibration recording (per-subject standardization), or adapt the general model
   with a few labelled minutes from the user. Adding the user's own data already
   gives 0.996–0.999 (§3.3); the next step is to check this across sessions recorded
   on different days.
4. **Handle the null class.** Keep label 0 as an "other" class, or reject windows
   whose predicted probability is low, and evaluate on the continuous stream.
5. **More people, more datasets.** Validate the protocol across datasets: train on
   MHEALTH, test on PAMAP2 (9 subjects) or on a smartphone dataset (30 subjects).
   Paired statistical tests on per-subject scores (Wilcoxon) would then tell whether
   two models really differ.
6. **Sensor placement.** The ankle carries 47 % of the importance and the ECG almost
   nothing. Yet a single sensor location generalizes poorly to new people (kNN, ankle
   only: 0.688 in LOSO). Studying pairs of locations would show the cheapest setup
   that still generalizes.

## 5.3 Conclusion

The way a HAR model is evaluated changes the conclusion more than the choice of
model. A random window-level split makes a 12-activity problem look solved (≈ 1.000).
A subject-aware evaluation shows the real performance for a new user (0.955) and how
much it varies from one person to another (0.889 for the hardest person with the
final model). Any study that claims generalization to new users should report
**LOSO or GroupKFold by subject**, with hyperparameters tuned only on the training
people, and with the mean, the standard deviation and the worst person.
