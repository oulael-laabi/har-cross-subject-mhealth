# Plan de travail — Groupe sujet 15 (HAR, MHEALTH)

Équipe : **Oula EL-LAABI · Dina EL KETTANI · Haidala LAAROUSSI** — Encadrant : Anass Knari

## 1. Ce qui est déjà en place (pipeline commun, à ne plus modifier sans accord des 3)

- `data/raw/MHEALTHDATASET/` : les 10 fichiers (exclus de git via `.gitignore`).
- Pipeline de référence : suppression du label 0 → fenêtres de 128 échantillons (2,56 s)
  **à l'intérieur de chaque segment d'activité** → 7 statistiques × 23 canaux = 161 features
  → `StandardScaler` dans le `Pipeline` (ajusté sur le train uniquement) → classifieur.
- `python main.py` et `python test.py` fonctionnent (vérifié le 24/11/2026).

## 2. Ce que disent déjà les données (mesures du 24/11, sans tuning)

| Capteurs | Modèle | Split aléatoire | Split temporel | LOSO (moyenne) | LOSO (pire sujet) |
|---|---|---|---|---|---|
| Tous (23 canaux) | kNN | 0,999 | 0,979 | 0,905 | 0,698 |
| Tous (23 canaux) | Random Forest | 0,999 | 0,998 | 0,954 | 0,860 |
| Accéléro poitrine seul | kNN | 0,983 | 0,983 | 0,760 | 0,513 |
| Accéléro poitrine seul | Random Forest | 0,984 | 0,982 | 0,803 | 0,664 |
| Accéléro bras seul | kNN | 0,965 | 0,937 | 0,691 | 0,474 |

(F1-macro, fenêtres 128 / pas 64.)

À retenir pour le rapport :
1. **Le split aléatoire ment** : ~0,999 alors qu'une personne jamais vue tombe à 0,70 (kNN).
2. **Le choix des sujets de test compte énormément** : avec les sujets 9 et 10 en hold-out,
   le Random Forest obtient 1,000 — mais un autre sujet descend à 0,86. Un seul hold-out
   ne suffit pas → LOSO.
3. Avec les 23 canaux le problème est presque trop facile ; l'écart devient spectaculaire
   avec un seul capteur (poitrine : 0,98 → 0,76). Bonne piste pour rendre les expériences parlantes.

## 3. Répartition

| | Oula | Dina | Haidala |
|---|---|---|---|
| Code | `src/data.py`, `src/preprocessing.py` | `src/evaluate.py` | `src/model.py`, `src/train.py`, `main.py`, `test.py`, `config.yaml` |
| Expérience | **A** `experiments/exp_preprocessing_leakage.py` : chevauchement 0/50/75 %, normalisation globale vs par fold, sous-ensembles de capteurs | **B** `experiments/exp_splits.py` : aléatoire, stratifié, temporel, hold-out sujets, LOSO ; F1 par sujet, plusieurs seeds | **C** `experiments/exp_tuning.py` : tuning sur le test vs nested CV ; protocole personnalisé vs général |
| Rapport | §2 Prétraitement | §4 Évaluation et résultats | §3 Modèles et hyperparamètres + recommandation finale |
| Oral (15 min) | ~5 min | ~5 min | ~5 min |

Ensemble : §1 Objectif, §5 Limites et perspectives, relecture croisée du code (chacun relit le module d'un autre).

## 4. Étapes

1. **Semaine 1** — chacun lit le code commun, lance `main.py`, et implémente son expérience.
2. **Semaine 2** — résultats en CSV dans `results/` + 1–2 figures chacun ; réunion pour croiser les conclusions.
3. **Semaine 3** — rapport (5–6 pages), slides, README final, nettoyage du code, repo GitHub public.

## 5. Règles communes

- Tous les paramètres dans `configs/config.yaml`, aucun chemin en dur.
- Chaque résultat du rapport doit sortir d'un script de `experiments/` (reproductible).
- Modèles uniquement ceux du cours de M. Moukafih.
- Une branche git par personne, fusion après relecture.

## 6. Tâches détaillées

### Oula — Prétraitement et fuites liées au prétraitement (Expérience A)
- [x] Relire et commenter `src/data.py` et `src/preprocessing.py` (responsable de ces modules).
- [x] Analyse exploratoire : répartition des labels (72 % de label 0), durée par activité et par sujet, allure des signaux → 1 figure.
- [x] Justifier : suppression du label 0, fenêtre 2,56 s, fenêtres à l'intérieur des segments, choix des 7 statistiques.
- [x] A1 — Chevauchement : pas = 128 / 64 / 32 (0 / 50 / 75 %), split aléatoire vs LOSO → `results/exp_overlap.csv` + figure.
- [x] A2 — Normalisation : scaler ajusté sur toutes les données avant le split vs dans le Pipeline → `results/exp_normalization.csv`.
- [x] A3 (option) — Sous-ensembles de capteurs : tous / poitrine / cheville / bras.
- [~] Rapport §2 Prétraitement : brouillon dans `docs/report_section2_preprocessing.md` ; slides à faire.

### Dina — Stratégies de découpage (Expérience B)
- [ ] Relire et commenter `src/evaluate.py` (responsable de ce module).
- [ ] B1 — Comparer aléatoire, stratifié, temporel, hold-out sujets, LOSO avec les 4 modèles → `results/exp_splits.csv`.
- [ ] B2 — Répéter aléatoire / stratifié avec 5 seeds pour avoir un écart-type.
- [ ] B3 — F1 par sujet en LOSO : quel sujet est le plus difficile, quelles activités sont confondues (matrice de confusion).
- [ ] B4 — Montrer que le hold-out {9, 10} donne 1,000 alors que d'autres sujets sont bien plus bas.
- [ ] Figure : F1 par stratégie (barres groupées par modèle).
- [ ] Rapport §4 Évaluation et résultats (~1,5 page) + ses slides.

### Haidala — Modèles, tuning et protocole final (Expérience C)
- [ ] Relire et commenter `src/model.py`, `src/train.py`, `main.py`, `test.py`, `configs/config.yaml` (responsable).
- [ ] Vérifier que les 4 modèles et leurs grilles correspondent au cours de M. Moukafih ; ajuster les grilles.
- [ ] C1 — Tuning sur le test (meilleur point choisi sur le score LOSO de test) vs nested CV → écart d'optimisme → `results/exp_tuning.csv`.
- [ ] C2 — Personnalisé (train/test sur la même personne, split temporel) vs général (LOSO) → `results/exp_personalized_vs_general.csv`.
- [ ] Choisir le modèle final et compléter le README (installation, entraînement, inférence).
- [ ] Rapport §3 Modèles et hyperparamètres + recommandation de protocole (~1,5 page) + ses slides.

### Tous les trois
- [ ] Créer le repo GitHub public, une branche par personne, fusion après relecture.
- [ ] Relecture croisée : Oula relit `evaluate.py`, Dina relit `train.py`, Haidala relit `preprocessing.py`.
- [ ] Rapport §1 Objectif et §5 Limites / perspectives, mise en page finale (5–6 pages).
- [ ] Slides communes (15 min), répétition de l'oral.
- [ ] Nettoyage final : pas de code mort ni de `print` de debug ; `main.py` et `test.py` relancés sur une installation propre.
