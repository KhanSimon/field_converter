# Inférence et réduction des saccades sans réentraînement

Les scripts chargent les checkpoints existants. Le lissage est appliqué au root
final, dans le repère monde du terrain, après la fusion des fenêtres. Les joints
3D et les projections 2D sont reconstruits à partir du root final. Les poids du
modèle, les embeddings et les features caméra ne sont pas modifiés.

## Lancer la séquence Ekstraklasa actuelle

Depuis la racine du dépôt :

```bash
mkdir -p slurms
sbatch scripts/inference/run_inference.sh
```

Ce lancement utilise :

- le Transformer `root_transformer_v1_delta_new_root_init_wo_vj_gi_pp_k`,
  son `config_used.yaml` et son checkpoint `best` ;
- `ekstraklasa_001999`, rééchantillonnée de 25 à 50 FPS ;
- le profil [ekstraklasa_smooth.yaml](../../configs/inference/ekstraklasa_smooth.yaml) :
  stride 5 et Butterworth à 2 Hz, ordre 3, appliqué aller-retour ;
- une sortie séparée dans
  `outputs/predictions/inference_smoothed/<run_name>/<sequence>/`.

Le job demande un GPU L40S dans `GPU_Compute`. Un stride de 5 génère environ
quatre fois plus de fenêtres qu'un stride de 20 ; un stride de 1 environ vingt
fois plus. Le temps exact dépend du batch et du GPU. Si nécessaire, augmenter
la limite Slurm avec `sbatch --time=08:00:00 ...`.

Les options sont réellement transmises au programme et remplacent les valeurs
par défaut. Par exemple, pour essayer un stride de 2 et une coupure à 3 Hz :

```bash
sbatch scripts/inference/run_inference.sh \
  --inference-stride 2 \
  --smoothing-config configs/inference/butterworth_3hz.json \
  --output-dir outputs/predictions/inference_stride2_3hz
```

Un `--sequence` explicite remplace la séquence Ekstraklasa par défaut ; répéter
l'option pour plusieurs séquences. Pour ne pas imposer de séquence ni de FPS,
utiliser le mode générique ci-dessous.

## Configurer les traitements

`--config` reste le **YAML exact de l'entraînement** : il décrit l'architecture,
les features et les statistiques de normalisation attendues par le checkpoint.
Ne pas l'éditer pour changer l'inférence.

`--inference-config` accepte un profil YAML ou JSON avec uniquement les champs
`source_fps`, `target_fps`, `inference_stride`, `smoothing` et `output_dir` :

```yaml
source_fps: 25
target_fps: 50
inference_stride: 5
output_dir: outputs/predictions/inference_smoothed
smoothing:
  family: butterworth
  cutoff_hz: 2.0
  order: 3
  min_segment_frames: 32
  max_gap_s: 0.25
```

Le CLI `--source-fps`, `--target-fps`, `--inference-stride`, `--smoothing-config` et `--output-dir` prime sur les
champs correspondants du profil. Les chemins sont relatifs au dossier courant ;
les scripts se placent à la racine du dépôt avant d'exécuter Python. Un stride
omis du profil/CLI conserve celui du YAML d'entraînement. Sans profil ni filtre,
le CLI Python direct conserve le comportement historique.

Les presets de filtre sont des JSON de `SmoothingConfig`, utilisables aussi en
YAML :

| Preset | Effet |
|---|---|
| `configs/inference/butterworth_2hz.json` | Réglage par défaut, plus fort |
| `configs/inference/butterworth_3hz.json` | Préserve davantage les variations rapides |
| `configs/inference/gaussian_80ms.json` | Gaussien, sigma 80 ms, support total 800 ms |
| `configs/inference/identity.json` | Désactive le lissage |

Butterworth est un filtre **hors ligne**, non causal, sans décalage de phase.
Il utilise une séquence à timestamps réguliers, sépare chaque trou de suivi et
chaque frontière de plan/identité, et conserve les segments de moins de 32
frames ou trop courts pour son padding. `order: 3` est l'ordre dans un sens ;
l'aller-retour donne un ordre effectif de 6. La coupure doit rester inférieure
à la fréquence de Nyquist. Le gaussien utilise les timestamps réels ; le preset
à `max_gap_s: 0.025` sépare chaque trou à 50 FPS. Aucun filtre ne fabrique une
position aux frames manquantes.

Pour revenir au stride et aux prédictions brutes du run actuel :

```bash
sbatch scripts/inference/run_inference.sh \
  --inference-stride 20 \
  --smoothing-config configs/inference/identity.json \
  --output-dir outputs/predictions/inference_identity
```

## Autre modèle ou séquence

Le mode générique accepte `MODEL EXACT_CONFIG [CHECKPOINT] [OPTIONS...]` :

```bash
sbatch scripts/inference/run_inference.sh \
  transformer \
  outputs/eval_reports/root_transformer_v1_delta_new_root_init_wo_vj_gi_pp_k/config_used.yaml \
  best \
  --sequence ekstraklasa_001999 \
  --source-fps 25 --target-fps 50
```

Le checkpoint peut être `best`, `last` ou un chemin `.pt` ; il vaut `best` si
omis. Les modèles acceptés sont `mlp`, `tcn` et `transformer`. Ce mode utilise
par défaut Butterworth 2 Hz et `inference_smoothed`, avec stride 5 pour les
modèles temporels TCN/Transformer, mais n'impose
**aucune séquence ni aucun FPS**. Sans `--sequence`, toutes les séquences
complètes de `--input-dir` sont traitées. Avec un `--inference-config` explicite,
ce profil fournit les réglages au lieu des valeurs par défaut du mode générique.
Un stride explicitement fourni à un MLP est rejeté : ce modèle prédit frame par
frame. Pour un profil MLP, omettre `inference_stride`.

Le rééchantillonnage est activé quand le FPS source est fourni par `source_fps`
dans le profil ou par `--source-fps`. Une source plus
lente est interpolée vers la cible (50 FPS par défaut), avec SLERP des rotations
caméra ; une source plus rapide est sous-échantillonnée. Le pipeline ne crée
pas de JPG : le viewer doit suivre `timestamps_s` et les positions source.

La cadence du NPZ et celle du viewer sont distinctes. Pour Ekstraklasa,
1000 frames source à 25 FPS produisent 1999 frames à 50 FPS : timestamps de
0 à 39,96 s, espacés de 20 ms. Une lecture complète en 56 s correspond à
environ 35,7 frames affichées par seconde. Modifier les FPS de sortie ne corrige
pas l'horloge du viewer. Dans `video_maker`, l'ancien callback arrondissait
`elapsed * fps` puis remettait l'origine temporelle à l'instant courant, perdant
les fractions de frame : avec des callbacks de 28 ms, 1,4 devenait 1 frame,
soit 35,7 FPS et environ 56 s pour cette séquence. Le viewer corrigé conserve
ces fractions et rattrape les retards en sautant les frames déjà dépassées.
Le profil `../video_maker/configs/interactive_viewer_ekstraklasa_50fps.yaml`
charge le NPZ lissé existant ; `fps: auto` lit `output_fps`, et `--fps 50`
permet une cadence explicite. Garder `temporal_speed: 1.0`.
Depuis le checkout local corrigé :

```bash
cd ../video_maker
python scripts/interactive_viewer.py \
  --config configs/interactive_viewer_ekstraklasa_50fps.yaml
```

Le profil commence à la frame 0 ; appuyer sur `Espace` pour lire. Il utilise les
prédictions déjà présentes dans `outputs/verification/inference_smoothing/stride5_2hz/`
du dépôt `field_converter` voisin. Adapter `paths.sequence_npz` et
`paths.pitch_points` si les données sont ailleurs. `--sequence-npz chemin.npz`
remplace le fichier de poses. Aucun nouveau job d'inférence n'est nécessaire
pour lire ce résultat à 50 FPS.

Les changements du viewer sont locaux, sans publication GitHub. Pour les
transférer vers un autre checkout de `video_maker`, copier le fichier
`outputs/verification/inference_smoothing/video_maker_50fps.patch`, puis depuis
la racine de ce checkout :

```bash
git apply --check /chemin/video_maker_50fps.patch
git apply /chemin/video_maker_50fps.patch
```

Le patch a été vérifié sur la version Git `f0665f34190c20d05e1d91f225a616409a26c4d8`.
L'affichage interactif nécessite l'environnement habituel du viewer avec Open3D.
Si le rendu est trop lent, l'horloge corrigée préserve la durée en sautant des
frames ; elle ne garantit pas que le GPU puisse dessiner 50 images distinctes
par seconde.

Un export vidéo hors ligne
doit fixer sa cadence d'encodage à 50 FPS indépendamment du temps de rendu.

Pour une chronologie absente du dataset, utiliser `--timestamps-path fichier.npy`
(ou `.npz` contenant `timestamps_s`), avec exactement une séquence. Des frontières
explicites peuvent être fournies avec `--reset-mask-path masque.npy`, de forme
`(T,)` ou `(N,T)`. Un filtre actif nécessite une chronologie finie et strictement
croissante ; ne pas inventer un FPS pour masquer une chronologie inconnue.

## Lisser les prédictions existantes, sans réinférer

Le post-traitement n'utilise ni GPU ni checkpoint. Il ne peut pas changer le
stride des prédictions déjà sauvegardées.

```bash
mkdir -p slurms
sbatch scripts/inference/postprocess_predictions.sh \
  --input outputs/predictions/inference/root_transformer_v1_delta_new_root_init_wo_vj_gi_pp_k/ekstraklasa_001999/predictions.npz \
  --output-dir outputs/predictions/postprocessed_2hz/root_transformer_v1_delta_new_root_init_wo_vj_gi_pp_k/ekstraklasa_001999 \
  --smoothing-config configs/inference/butterworth_2hz.json \
  --normalization-stats data/features_normalized_wo_k/normalization_stats.npz
```

Ici, `--output-dir` est le **dossier exact de la séquence**, sans ajout automatique
de `<run>/<sequence>`. Les anciens NPZ nécessitent `--normalization-stats` du run
pour reconstruire les coordonnées normalisées ; les nouveaux exports conservent
ces statistiques. Le post-traitement repart du root brut sauvegardé lorsqu'il
existe, afin d'éviter de lisser une sortie déjà lissée. `--no-csv` omet le CSV ;
`--overwrite` autorise explicitement le remplacement d'une sortie existante.

Le script utilise `CPU_Compute`. La partition et les ressources peuvent être
remplacées avant le nom du script : `sbatch --partition=CPU_Compute --mem=16G ...`.

## Sorties et mesure du gain

Chaque sortie contient `predictions.npz`, `root_predictions.csv` (sauf
`--no-csv`) et `summary.json`. Les tableaux sont denses `(N,T,...)` ; les positions
non prédites restent `NaN`.

Les clés `root_world_raw_m`, `root_raw_m` et `root_raw_norm` conservent le root brut
avant lissage. Les clés `root_world_pred_m`, `root_pred_m`, `root_pred_norm`, les
joints et les projections correspondent au résultat final. La correction brute
émise par le modèle est distincte de la correction finale après post-traitement :
`root_delta_pred_norm` et `root_delta_pred_cam_m` conservent la sortie brute du
modèle ; `root_delta_final_norm` et `root_delta_final_cam_m` donnent le root final
moins le root initial. Les nouveaux NPZ conservent aussi
`root_normalization_mean_m` et `root_normalization_std_m` pour le retraitement.

`summary.json` conserve le filtre effectif et `temporal_inference`
(`window_size`, `training_stride`, `inference_stride`, `aggregation`). Sous
`smoothing_diagnostics`, `before` et `after` donnent :

- `median_second_difference_cm` et `p95_second_difference_cm` : changement brusque
  du déplacement entre frames, en centimètres ;
- `hp3hz_pooled_rms_cm` : amplitude RMS de la composante supérieure à 3 Hz ;

Dans ce même bloc, `reduction_percent` donne la baisse de chaque métrique entre
la sortie brute et la sortie finale ; `root_shift_rms_cm` et `root_shift_p95_cm`
donnent l'ampleur du déplacement appliqué. Le passe-haut utilise les segments
réguliers d'au moins 256 frames, en excluant 50 frames à chaque extrémité ; il
vaut `null` si aucune portion ne permet la mesure. Les secondes différences
utilisent les triples de frames consécutives observées et sont exprimées en
centimètres par indice de frame au carré, sans constituer une accélération en
m/s². Les compteurs `num_triples` et `num_highpass_positions` indiquent le nombre
de positions utilisées.

Une réduction de saccades n'est pas une mesure de précision 3D : Ekstraklasa n'a
pas de GT. L'erreur de reprojection contre SAM2D reste un indicateur indirect.
Les résultats d'un filtre sur stride 20 ne prédisent pas ceux d'un stride 5 ;
le résumé mesure le gain de lissage sur la prédiction brute du lancement courant.

## Environnement et données

Lancer `sbatch` depuis la racine et créer `slurms` **avant la soumission** : Slurm
ouvre les logs avant l'exécution du script. La racine est le dossier de soumission
Slurm, ou le chemin déduit du script pour un lancement local ;
`FIELD_CONVERTER_ROOT` permet de la remplacer :

```bash
FIELD_CONVERTER_ROOT=/chemin/field_converter \
  sbatch scripts/inference/run_inference.sh
```

Les scripts activent `cv_train_clean` via EasyBuild/Anaconda3 lorsqu'ils sont
disponibles. Le cache et les temporaires du job vont dans
`.cache/inference_jobs/<job>_<task>_<pid>/`, avec `TMPDIR`, XDG, Matplotlib, Torch,
Numba et joblib redirigés vers ce dossier. Ces fichiers peuvent être supprimés
après la fin du job. Les avertissements de `slurmstepd` sur `/tmp` peuvent précéder
le démarrage du script ; les processus Python utilisent ensuite le cache du dépôt.

Les entrées attendues restent :

```text
data/data_inference/
  boxes/<sequence>.npy
  cameras/<sequence>.npz          # K, R, t ; k optionnel
  skel_2d/<sequence>.npy
  skel_3d_relative/<sequence>.npy
  frames/<sequence>/*.jpg         # optionnel
```

Les artefacts de preprocessing sont écrits dans `features/`,
`features_normalized/`, `ground_intersection/`, `root_init_cam/` et
`root_init_cam_normalized/` du dossier d'entrée, sauf `--no-save-intermediate`.
Les conventions du terrain, de la caméra et de `--world-alignment` sont décrites
dans [le README du package](../../src/field_converter/inference/README.md).

## Vérifier les scripts sans lancer de job

Les tests substituent un Python factice et isolent le `PATH`, sans activer
Conda/modules ni exécuter le modèle :

```bash
python -m unittest discover -s tests -p 'test_inference_slurm.py' -v
```

Ils vérifient les commandes par défaut, les overrides et profils, le mode MLP
sans stride, la conservation des arguments contenant des espaces, le script CPU
et la résolution de la racine depuis une copie du script dans le spool Slurm.
