# Subject and requirements checklist

## Subject 15 — Human Activity Recognition: Data Splitting and Cross-Subject Generalization

> Use the MHEALTH wearable-sensor dataset to investigate how data splitting and validation
> affect human activity recognition on previously unseen participants. Build a common
> preprocessing and feature-extraction pipeline with classical classifiers, then compare
> random and stratified window-level splits, temporal splits, subject-based splits, and
> subject-aware cross-validation. Analyze how overlapping windows, normalization fitted on
> all data, and hyperparameter tuning on the test set can inflate performance estimates.
> Recommend an evaluation protocol appropriate for personalized or general-purpose activity
> recognition.

| Part of the subject | Where it is answered |
|---|---|
| Common preprocessing and feature extraction | `src/preprocessing.py`, report §2 |
| Classical classifiers | `src/model.py` (kNN, logistic regression, SVM, random forest, LDA, QDA) |
| Random and stratified window-level splits | Exp B, `src/evaluate.py` |
| Temporal splits | Exp B (`temporal_split`, with a gap) |
| Subject-based splits, subject-aware CV | Exp B (hold-out, every pair of subjects), LOSO / GroupKFold |
| Overlapping windows | Exp A1 |
| Normalization fitted on all data | Exp A2 |
| Hyperparameter tuning on the test set | Exp C1 |
| Recommended protocol (personalized vs general) | Exp C2–C3, README "Recommended protocol", report §3.4 |

## Project guidelines (2026/2027) → this repository

| Requirement | Status |
|---|---|
| Justify the data and processing pipeline rather than maximize the score | Experiments A–D isolate one choice at a time |
| Report 5–6 pages: objective, preprocessing, models and search space, evaluation, improvements | Drafts in `docs/` (§2, §3, §4, Exp D); §1 and §5 to write |
| Models covered in Prof. Moukafih's course | kNN, logistic regression, SVM, random forest, LDA / QDA (lecture 4, GDA) |
| Public GitHub repository | Repository ready; visibility to switch to public |
| Modular code, one responsibility per module | `src/data`, `preprocessing`, `model`, `train`, `evaluate`, `utils` |
| Docstrings and comments on non-obvious choices | Every module and experiment script |
| No unused code, unnecessary files or debug statements | Data, virtual environment and caches are git-ignored |
| Single training entry point (load → preprocess → train → save) | `main.py` |
| Independent inference script on unseen samples | `test.py` (subjects 9 and 10, never used for training) |
| README: install, train, run inference | `README.md` |
| Settings in a configuration file | `configs/config.yaml` |
| Saved trained model | `models/best_model.pkl` |
| Oral presentation with slides, same narrative as the report | 10 min + 5 min questions (23 Dec 2026) |
