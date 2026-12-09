# Comparaison MLP, TCN, Transformer et lissage du root

Depuis la racine du dépôt, avec l'environnement **cv_train_clean** déjà installé :

```bash
sbatch scripts/comparison/dry_run.sh
sbatch scripts/comparison/submit_campaign.sh
```

Le dry-run fige le plan, écrit les YAML et affiche les dépendances sans soumettre
les entraînements. Le second script soumet automatiquement : préparation CPU →
60 essais GPU → sélection CPU → 45 entraînements finaux GPU avec évaluation →
agrégation CPU. Les arrays sont séquentiels (`%1`) : un seul L40S à la fois.
Ces commandes sont fournies pour lancer la campagne ; l'implémentation et ses
tests ne lancent pas les longs entraînements.

Le manifeste est [matched_v1.yaml](../../configs/comparison/matched_v1.yaml).
Modifier ce fichier **avant** le premier dry-run. Une fois le plan créé, les
changements de manifeste, de configurations de base ou de fichiers de features
sont refusés ; utiliser un nouveau `campaign_name` pour un nouveau protocole.
Les noms de matchs ne sont pas choisis à partir des nouveaux résultats.

## Protocole commun

| Fold | Test complet | Validation complète | Train |
|---|---|---|---|
| eng_fra | ENG_FRA | BRA_KOR | six autres matchs |
| cro_mor | CRO_MOR | BRA_KOR | six autres matchs |
| arg_cro | ARG_CRO | ARG_FRA | six autres matchs |
| fra_mor | FRA_MOR | MOR_POR | six autres matchs |
| net_arg | NET_ARG | BRA_KOR | six autres matchs |

Les 89 clips des huit matchs actuellement disponibles sont répartis par match.
Le split de chaque fold est écrit dans `plan.json` avant les expériences. Aucun
clip, joueur ou fenêtre de son match de test n'est utilisé dans son train/valid.
Le normaliseur existant calcule ses statistiques uniquement sur son train.
Les identifiants `(séquence, personne, frame)` de la population valid/test et le
hash des statistiques sont conservés dans `prepared.json`. Une différence de
population entre modèles provoque une erreur, sans intersection silencieuse.

Les trois architectures utilisent `training/features.py`, la même liste de
champs, le même ordre C (joint puis coordonnée), les mêmes unités, les mêmes
statistiques et la même politique NaN/Inf → zéro **pour les features seulement**.
Le schéma complet et ses slices sont dans `plan.json` ; la configuration par
défaut donne **370 features**. `root_init` peut être activé comme input commun
(373 features), tout en restant obligatoire comme initialisation de la cible
résiduelle. Une initialisation non finie n'est jamais remplacée par une fausse
observation. Les masques des joints restent distincts des features imputées.

Le MLP reçoit une frame. TCN et Transformer reçoivent les mêmes features dans
une fenêtre de 41 frames à 50 FPS, soit **0,8 s entre première et dernière frame**.
La fusion `nearest_center` garde, pour chaque frame, la prédiction de la fenêtre
dont le centre est le plus proche ; la fenêtre antérieure gagne les égalités.
Ce choix garde le support effectif dans une seule fenêtre de 41 frames. Une
moyenne de toutes les fenêtres chevauchantes pourrait réunir jusqu'à 81 frames ;
les anciens évaluateurs conservent cette moyenne par défaut, et cette campagne
utilise explicitement la fusion bornée dans l'entraînement, l'évaluation et
l'inférence. Aux bords, le contexte disponible peut être asymétrique ; le support
total reste borné. Les modèles temporels sont non causaux.

Cible commune : `root_init_norm + résidu`, comparée au root caméra normalisé.
Loss commune : SmoothL1 du root, axes uniformes, sans loss de vitesse,
d'accélération, de projection ni de pose différente selon l'architecture.
Critère de checkpoint et d'hyperparamètres : **erreur du root monde en mètres**.

## Recherche et coût

Chaque couple fold × architecture a quatre essais indépendants (seed 1729),
12 epochs maximum, patience 4 et plafond de 1,75 h d'entraînement. Les espaces
sont propres à chaque architecture, avec LR/weight decay logarithmiques,
dropout et capacités différentes. Les quatre capacités sont parcourues dans
un ordre aléatoire fixe. Le MLP peut atteindre `[1024, 1024, 512]` ou cinq couches
de 512 ; les paramètres réellement construits sont enregistrés. Quatre essais
restent une recherche limitée, pas une garantie d'optimum global.

Après sélection sur **validation seulement**, chaque meilleur réglage est
réentraîné depuis zéro avec les seeds **1235, 2027, 31415**, appariées entre les
trois architectures. Maximum 45 epochs, patience 10, plafond d'entraînement
6,5 h. Aucun poids/optimizer d'un essai de recherche n'est réutilisé. Les filtres
réutilisent les prédictions de ces réseaux et ne lancent aucun entraînement.

Les plafonds d'entraînement totalisent **397,5 GPU-heures**. Les réservations
Slurm (2 h/essai, 8 h/final, avec marge pour I/O, validation et filtres)
totalisent au maximum **480 GPU-heures, soit 20 jours de calcul séquentiel** pour
une première soumission réussie. Cette borne exclut la file d'attente, la
préparation CPU et les nouvelles réservations pour reprendre des jobs échoués.
Un budget dépassé arrête l'entraînement, évalue et conserve le meilleur checkpoint
disponible ; un dernier epoch partiel est signalé explicitement. Le rapport
permet donc de distinguer convergence/early stopping et interruption par budget.

Dimensionnement à partir des anciens états et logs L40S :

| Ancien run | Temps total train/évaluation | Epochs |
|---|---:|---:|
| primary_mlp_full_s1235 | 3,43 h | 21 |
| primary_tcn_full_s1235 (41 frames) | 3,38 h | 23 |
| primary_tcn_full_s2027 (41 frames) | 7,33 h | 51 |
| primary_transformer_window_41_s1235 | 4,74 h | 33 |

Sources locales : `outputs/ablation/unseen_match_v1/states/*.json`, avec les
logs `slurms/slurm_687880_{0,19,20}.err` (environ 495/491/543 s par epoch de
train pour TCN/Transformer/MLP). Les nouvelles capacités, populations et I/O
peuvent changer ces durées ; les plafonds sont configurables et leur somme est
vérifiée avant soumission. Le temps mesuré par tâche, les GPU-heures, le GPU,
la version PyTorch, les seeds, les paramètres et la raison d'arrêt sont écrits
dans `states/` et `eval_reports/`. Le compteur inclut l'évaluation et le réglage
CPU des filtres pendant la réservation GPU ; ce n'est pas une mesure d'utilisation
effective des unités de calcul du GPU. `training_seconds_total` cumule séparément
le temps d'entraînement et sert au plafond d'entraînement lors d'une reprise ;
le temps de post-traitement ne réduit pas ce plafond.

Mesure CPU locale complémentaire sur 34 473 prédictions brutes de l'ancienne
validation MLP (271 trajectoires, un thread) : environ 31 700/18 100/9 200/8 500
frames/s pour Gaussian/SG/Kalman/RTS. Extrapoler aux 394 604 frames du cache et
aux six essais de chaque famille donne environ 12 minutes de filtrage, hors
inférence, métriques et I/O. C'est une estimation de débit sur un échantillon,
sans GT ni sélection de paramètres ; sa grille frame/50 sert uniquement au
benchmark, les expériences utilisent les PTS réels. La mesure est conservée
dans `outputs/comparison/preflight_checks/smoothing_runtime.json`.

## Filtres et frontières temporelles

Interface commune : `postprocessing.smooth_root_world(root_world_m, timestamps_s,
config, valid_mask=..., reset_mask=...)`. Elle ne reçoit aucune GT ni confiance
calculée avec la GT. Elle est utilisée par les deux évaluateurs, par les caches
de la campagne et par l'export d'inférence.

Le root final est dénormalisé, fusionné, puis transformé en monde **avant**
filtrage. Les articulations sont reconstruites avec la pose relative inchangée
et le root filtré. Les caches et l'agrégateur vérifient numériquement l'invariance
du Local MPJPE. Pas de clipping, correction au sol ou suppression d'outliers.
Les sauts restent dans la population évaluée.

| Variante | Paramètres/unités | Accès au futur |
|---|---|---|
| identity | aucun | non |
| gaussian | sigma en secondes, support total ≤0,8 s | oui, symétrique |
| savgol | durée en secondes, degré 2 ou 3, support ≤0,8 s | oui |
| kalman | q en m²/s³, variance de mesure en m² | non |
| rts | mêmes paramètres que Kalman, segment complet | oui, référence hors ligne à contexte plus large |

Kalman : état `[px,py,pz,vx,vy,vz]`, modèle à vitesse constante,
`F = [[I, dt I], [0, I]]` et
`Q = q [[dt³/3 I, dt²/2 I], [dt²/2 I, dt I]]` (accélération blanche continue).
`R = measurement_var I`. Initialisation à la première position observée,
vitesse nulle, variance de position `R`, variance de vitesse positive recherchée.
Mise à jour de Joseph et systèmes linéaires résolus sans inversion explicite.
RTS ajoute le passage arrière sur les états du passage avant.

Tous les paramètres positifs sont tirés logarithmiquement sur la validation
cachée de chaque checkpoint final : six essais par famille, seed 271828. Chaque
meilleur filtre de famille est conservé, ainsi que l'identité. Le meilleur parmi
identity/gaussian/savgol/kalman est figé dans `filters.json` **avant** l'inférence
et l'évaluation test. RTS est réglé lui aussi sur validation et présenté séparément.
Les variantes de chaque modèle utilisent exactement ses mêmes prédictions brutes.

Chaque clip et chaque identité sont indépendants. Les resets explicites
(`reset_mask`, `shot_ids`, `track_ids`, `segment_ids`, formes `(T,)` ou `(P,T)`),
les discontinuités de caméra et les longues absences coupent fenêtres et filtres.
Pour une absence courte (≤0,25 s entre observations), Kalman peut propager son
état ; Gaussian/SG peuvent utiliser les observations voisines existantes. Aucune
position manquante ne devient une observation ou un score évalué. Les NaN et les
masques invalides sont conservés. Les dérivées ne sont évaluées que sur des frames
observées adjacentes, sans traverser une absence ou une frontière.

Les timestamps présents dans les features ou les overrides sont prioritaires.
Sinon, la préparation décode les PTS des vidéos locales par OpenCV, vérifie
strictement leur monotonie, leur longueur et les 50 FPS ; elle n'invente pas un
FPS. Les bords Gaussian sont tronqués et renormalisés. SG convertit la durée en
un nombre impair de frames, sans agrandir son support, puis ajuste le polynôme
sur les vrais timestamps (SG usuel sur grille régulière). Les fenêtres trop
courtes pour le degré demandé restent brutes ; une observation seule reste brute.

Les frontières de plan fournies sont prioritaires. En leur absence, la détection
conservative par histogramme HSV et discontinuité des extrinsèques sert de secours,
et ses seuils/resets sont enregistrés. Une détection automatique ne garantit pas
de reconnaître tous les changements de plan : pour des clips contenant des coupes
non détectées ou des changements d'identité non annotés, fournir les masques
autoritaires via `context.timeline_overrides_dir/<sequence>.npz` **avant** la
préparation. Ces masques ne doivent pas être obtenus à partir de l'erreur GT test.

## Résultats, reprise et dépendances

Tout est isolé dans `outputs/comparison/matched_v1/`, avec les données normalisées
dans `data/comparison/matched_v1/<fold>/`. Les anciens runs restent utilisables.

`summary/` contient les métriques valid/test par fold/seed/variante, moyennes et
écarts types entre seeds puis entre matchs (matchs pondérés également), différences
appariées au MLP brut, audit de complétion et figures PNG/PDF. Il rapporte au moins
MLP brut + chaque filtre, TCN brut, Transformer brut et chacun avec son filtre
choisi sur validation. Seuls les folds où toutes les architectures et toutes les
seeds sont complètes entrent dans les comparaisons agrégées. Les résultats non
causaux ne permettent aucune conclusion de temps réel.

Suivi : `squeue -u "$USER"`. Les IDs sont dans `submission.json`. Relancer
`submit_campaign.sh` soumet uniquement les indices incomplets. Une campagne dont
des jobs sont encore actifs ne peut pas être soumise une seconde fois. Chaque
ID est enregistré dès la réponse de Slurm, même si une étape suivante échoue ;
l'historique est conservé dans `submissions/`.

Une évaluation ou un export manquants réutilisent le checkpoint terminé et le
filtre figé. Les empreintes des artefacts sont vérifiées avant de considérer
une tâche complète ; un artefact modifié est refusé. Un checkpoint terminé
manquant doit être restauré, ou faire l'objet d'une nouvelle campagne. La
configuration de recherche sélectionnée est revérifiée avant chaque entraînement
final, et les populations valid/test sont vérifiées contre leurs hashes figés.
Un entraînement interrompu sans résumé repart de zéro dans le budget d'entraînement
enregistré restant, et ses heures déjà enregistrées sont cumulées.
Après un échec, Slurm peut conserver les étapes dépendantes en attente
`DependencyNeverSatisfied` ; annuler ces anciennes étapes en attente avant une
nouvelle soumission. Agrégation manuelle, y compris pour campagne partielle :

```bash
sbatch scripts/comparison/aggregate.sh
```

Aucun téléchargement de poids, modèle externe, Optuna ou SciPy n'est nécessaire.
NumPy/PyTorch/PyYAML/matplotlib/tqdm et OpenCV sont déjà présents dans
`cv_train_clean` vérifié ici. OpenCV ne sert qu'à lire les vidéos locales pendant
la préparation CPU ; avec des timelines fournies, il n'est pas requis pour le
lissage. Aucun `pip install` ni accès Internet n'est lancé sur la couche calcul.
Les scripts réutilisent l'activation conda et les dossiers temporaires courts des
scripts d'ablation existants.

Pour appliquer un filtre figé en inférence, ajouter aux options habituelles :

```bash
python -m field_converter.inference --model-type mlp \
  --config outputs/comparison/matched_v1/configs/eng_fra_mlp_s1235.yaml \
  --checkpoint best --input-dir data/data_inference --source-fps 50 \
  --smoothing-config outputs/comparison/matched_v1/eval_reports/eng_fra_mlp_s1235/filters.json
```

On peut fournir `--timestamps-path` (`.npy` ou `.npz` avec `timestamps_s`) et
`--reset-mask-path` (`.npy`) pour une seule séquence. Sans timestamps valides,
un filtre temporel échoue explicitement ; l'identité conserve le comportement
historique. Les roots bruts, filtrés et les joints reconstruits sont exportés.

Tests sans téléchargement, dans `cv_train_clean` :

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m unittest discover -s tests -p 'test_root_comparison.py' -v
```

Ils couvrent la causalité, les PTS irréguliers, le support borné, gaps/resets,
masques/NaN, identité des features, population des fenêtres, reconstruction et
Local MPJPE, puis une campagne synthétique complète (18 recherches + 27 runs
finaux CPU) avec trois folds et trois seeds, sans entraînement GPU de production.
Ils vérifient aussi les reprises sans réentraînement, les configurations et
populations figées, la conservation des IDs après un échec de soumission,
les arrays partiels et le refus d'une double soumission active.
