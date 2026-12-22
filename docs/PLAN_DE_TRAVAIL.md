# Plan de travail — Groupe sujet 15 (HAR, MHEALTH)

Équipe : **Oula EL-LAABI · Dina EL KETTANI · Haidala LAAROUSSI** — Encadrant : Anas Knari

Soutenance : **mercredi 23 décembre 2026, 12h00, Teams** — 10 min de présentation +
5 min de questions, caméras allumées, note individuelle (chacun présente et répond à au
moins une question ; les questions peuvent porter sur **tout** le projet).

## 1. Pipeline commun (figé)

Suppression du label 0 (72 % des lignes) → fenêtres de 128 échantillons (2,56 s, pas 64 =
50 % de chevauchement) **à l'intérieur de chaque segment d'activité** → 7 statistiques ×
23 canaux = 161 features → `StandardScaler` dans le `Pipeline` (ajusté sur le train
uniquement) → classifieur. Paramètres dans `configs/config.yaml`.

## 2. Répartition et état

| | Oula | Dina | Haidala |
|---|---|---|---|
| Modules | `src/data.py`, `src/preprocessing.py` | `src/evaluate.py` | `src/model.py`, `src/train.py`, `main.py`, `test.py`, `config.yaml` |
| Expérience | **A** `exp_preprocessing_leakage.py` ✅ | **B** `exp_splits.py` ✅ | **C** `exp_tuning.py` ✅ |
| Rapport | §2 Prétraitement ✅ brouillon | §4 Évaluation ✅ brouillon | §3 Modèles ✅ brouillon |
| Oral (10 min) | ~3 min : tâche, données, prétraitement, Exp A | ~3 min : découpages, LOSO, Exp B | ~3 min : tuning, modèle final, démo, conclusion |

**Exp D** (`exp_extra.py`, points du suivi avec l'encadrant) ✅ : data cleaning, équilibre
des classes, heatmap de corrélation et élimination de features, importance des features,
LDA / QDA (cours, chapitre 4 GDA), ROC-AUC, overfitting. Texte : `report_extra_analyses.md`.

**Notebook** `notebooks/demo.ipynb` ✅ : tout le projet en ~1 min (local ou Colab).

Consignes du projet et correspondance avec le dépôt : `SUBJECT_AND_REQUIREMENTS.md`.

## 3. Points demandés au suivi → où ils sont traités

| Point de l'encadrant | Où |
|---|---|
| Visualiser les signaux | EDA `fig_eda_signals.png`, notebook §1 |
| Équilibre des catégories, est-ce normal ? | D1 `fig_class_balance.png` (oui : sauts = 20 s au lieu de 1 min) |
| Data cleaning | D1 `extra_data_quality.csv` (0 manquant, 0 doublon) |
| Feature engineering | §2, Exp A3 (capteurs) |
| Corrélation (heatmap), élimination ? | D2 `fig_correlation.png`, `extra_correlation.csv` |
| Normalisation / standardisation ? | Exp A2 (scaler global vs par fold) |
| Feature la plus importante | D3 `fig_importance.png` (cheville 47 %, ECG 0,2 %) |
| Train / test / validation | Exp B (5 découpages) + nested CV (Exp C) |
| Modèles : KNN, linéaire, LDA, QDA | Exp B/C (kNN, régression logistique, SVM, RF) + D4 (LDA, QDA) |
| Optimiser les hyperparamètres | Exp C (GridSearchCV + GroupKFold, nested) |
| Métrique adaptée, AUC | D4 (ROC-AUC sature à 0,97–0,999 → F1-macro gardé) |
| Validation croisée, overfitting ? | LOSO partout ; D4 écart train/test (4–10 points) |
| `.pkl`, `main.py` | `models/best_model.pkl`, `main.py`, `test.py` |

## 4. Reste à faire avant la soutenance

- [ ] **Rendre le dépôt GitHub public** (exigé par les consignes).
- [x] Rapport : brouillons §1 Objectif (`report_section1_objective.md`) et §5 Limites et
      perspectives (`report_section5_future_work.md`).
- [ ] Rapport : intégrer l'Exp D dans §2–§4, assemblage final (5–6 pages).
- [ ] Slides (10 min, même plan que le rapport) + démo (`test.py` ou notebook).
- [ ] Chacun relance son expérience et sait l'expliquer ; chacun maîtrise aussi les
      expériences des deux autres.
- [ ] Répétition chronométrée (10 min max).

## 5. Règles communes

- Tous les paramètres dans `configs/config.yaml`, aucun chemin en dur.
- Chaque résultat du rapport sort d'un script de `experiments/` (reproductible).
- Modèles du cours de M. Moukafih uniquement (kNN, régression logistique, SVM, arbres et
  ensembles, LDA / QDA).
- Une branche par sujet de travail, fusion par pull request.
