# Ekstraklasa-3D · pilote local

Le pilote réutilise Ball3D, le tracking conservateur existant, SAM 3D Body DINOv3/MHR et les checkpoints FIFA de Field Converter. Les meshes humains représentent des pseudo-annotations. Le protocole expérimental et les empreintes sont dans `outputs/ekstraklasa_3d_pilot`. Les vidéos et figures sont destinées au travail interne. [Ball3D](https://github.com/lukaszgrad/ball3d/blob/main/DATA.md) · [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) · [Field Converter](https://arxiv.org/abs/2609.10498)

## Étapes reproductibles

Les chemins sont définis par `configs/ekstraklasa_3d/pilot.json` depuis la racine du dépôt. Les commandes ci-dessous supposent la présence du relevé PTS dans `metrics/video_packet_pts.csv`, obtenu par `ffprobe -select_streams v:0 -show_packets -show_entries packet=pts -of csv=p=0`. Le Python `ball_traj` fournit Arrow et OpenCV. Le Python `cv_train_clean` fournit le moteur de Field Converter. Le Python GPU `yolo` est utilisé par le script SAM.

~~~bash
DATA_PY=../../.conda/envs/ball_traj/bin/python
FIELD_PY=../../.conda/envs/cv_train_clean/bin/python
export PYTHONPATH="$PWD/src:$PWD"

"$DATA_PY" -m experiments.ekstraklasa_3d.audit inventory
"$DATA_PY" -m experiments.ekstraklasa_3d.audit geometry
"$DATA_PY" -m experiments.ekstraklasa_3d.stage
"$DATA_PY" -m experiments.ekstraklasa_3d.gather --ball-audit
"$DATA_PY" -m experiments.ekstraklasa_3d.ball_clock
"$DATA_PY" -m experiments.ekstraklasa_3d.provenance
sbatch scripts/ekstraklasa_3d/fifa.sh
~~~

Après la fin des validations, `"$FIELD_PY" -m experiments.ekstraklasa_3d.temporal` agrège les scores. Le mode `audit cuda` du script SAM calcule les neuf frames d’audit et vérifie MHR dans un autre processus. Soumettre ensuite `full cuda` sur des GPU disponibles. Les deux modes utilisent le même cache. `scripts/ekstraklasa_3d/finish.sh` rassemble les prédictions, calcule le raffinement, valide l’export et produit les visuels.

Les reprises relisent les clés, les boîtes, K et les PTS du cache avant de passer au lot suivant. Les nouvelles frames sont réservées par un lien atomique entre nœuds. Une interruption normale libère le lien. Si une interruption forcée laisse une entrée `.lease` sans résultat, celle-ci indique le nœud, le PID et le job propriétaire. Vérifier la fin de ce job avant de retirer son entrée de réservation dans le cache. Un export interrompu après le raffinement peut reprendre avec l’argument `resume-export` du script Slurm, en troisième position après le fichier de configuration et le mode `full` ou `smoke`.

Le répertoire `runtime` contient Zarr 2.18.7 et les versions utilisées pour le pilote. Pour un nouveau poste de lecture, installer `zarr==2.18.7` et `numcodecs==0.15.1` ainsi qu’Arrow, NumPy et pandas. Pour reconstruire et visualiser, ajouter Torch, OpenCV, Matplotlib et Plotly. Le moteur de reconstruction utilise uniquement l’asset MHR validé, les paramètres exportés et la topologie.

~~~python
from experiments.ekstraklasa_3d.dataset import Dataset

pilot = Dataset("outputs/ekstraklasa_3d_pilot/dataset_pilot")
rows = pilot.index(frame=28568)
player_joints = pilot.poses["joints_final_world"].oindex[rows]
quality_rows = pilot.index(frame=28568, quality=True)
mhr_inputs = pilot.mesh_parameters(rows[pilot.quality.mesh_valid.to_numpy()[rows]])
~~~

La commande `python -m experiments.ekstraklasa_3d.dataset --validate` contrôle les comptes, clés, tenseurs et empreintes de l’export. La commande `python -m experiments.ekstraklasa_3d.mesh_tools --frame 28568 --export-frame /tmp/ek3d_meshes.npz` reconstruit les paramètres Zarr pour cette frame. `--smoke` sélectionne la version locale à neuf frames. Ces commandes lisent les assets privés locaux. Les trajectoires du ballon conservent les indices et les annotations Ball3D d’origine. Un décalage ponctuel est décrit dans le rapport géométrique.

## Deuxième mi-temps complète

La configuration `configs/ekstraklasa_3d/half2.json` prépare 73 partitions de 1 000 images au plus. Les prédictions SAM couvrent chacune des images une seule fois par empreinte. Field Converter lit jusqu’à 45 images de contexte de chaque côté et publie le cœur à 25 Hz. Les partitions enregistrent leurs bornes, leur décalage global d’observations et les empreintes des modèles. Les fichiers d’entrée validés, l’état de préparation et les mesures sont sous `outputs/ekstraklasa_3d_half2`.

| Script | Usage |
| --- | --- |
| `prepare_half2.sh` | Préparer les observations et métadonnées, vérifier la vidéo et la calibration sur CPU |
| `check_chunks.sh` | Comparer les trois extraits continus et découpés, puis valider un export Parquet/Zarr de test |
| `benchmark_l40s.sh` | Mesurer le débit, la mémoire et la fidélité, puis publier `configs/deployment_l40s.json` si les contrôles passent |
| `campaign_sam.sh` | Calculer ou reprendre sur une L40S, avec une demande de 48 heures par allocation |
| `campaign_export.sh` | Publier et vérifier les partitions Parquet/Zarr sur CPU. Avec `--gpu-job`, générer aussi les statistiques, les vidéos et le rapport final |
| `submit_half2.sh` | Enchaîner la première allocation, les reprises conditionnelles et l’export CPU après succès |

Une fois la campagne autorisée et le fichier de déploiement validé, lancer depuis la racine du dépôt. Le dernier argument est le nombre maximal de tentatives GPU. Slurm rend une tentative suivante éligible après l’échec de la précédente. Chaque export est lié au succès de sa tentative GPU.

~~~bash
bash scripts/ekstraklasa_3d/submit_half2.sh configs/ekstraklasa_3d/half2.json 2-00:00:00 2
~~~

Pour une reprise manuelle, soumettre à nouveau `campaign_sam.sh` avec la même configuration, puis `campaign_export.sh` après succès. La limite de temps peut être ajustée avec `sbatch --time=…`. L’option `--available`, après le chemin de configuration du script d’export, permet de publier les partitions dont le cœur et le contexte sont prêts.

Le cache de campagne publie chaque paquet synchronisé par lien atomique sans remplacement. Un propriétaire actif garde sa réservation. Un nouveau propriétaire peut demander la génération suivante après libération explicite ou après constat de la fin de l’ancien processus par Slurm. Les erreurs d’E/S transitoires sont réessayées. Le signal de fin d’allocation laisse au processus le temps de publier le paquet en cours. Les preuves de progression se trouvent dans `predictions/sam_raw/<empreinte>/progress` et les journaux par tentative dans `logs` et `metrics`.

Le manifeste `dataset/manifest.json` indique le sous-répertoire à ouvrir avec `Dataset` pour chaque image. `obs_index` indexe les deux groupes Zarr dans sa partition. Ajouter `first_observation` du manifeste de la partition pour obtenir la position globale. Les clés `match_id`, `half_id`, `file_name` et `detection_id` restent l’identité des observations. Chaque partition contient les caméras, le ballon, les tracklets, les masques de qualité, les poses, les paramètres MHR et la topologie. Les vertices complets sont conservés sur les images d’audit du benchmark.

### Audit numérique et lancement conditionnel

`python -m experiments.ekstraklasa_3d.precision_audit` avec le Python `ball_traj` recalcule les sorties Field Converter sur les caches du benchmark et du pilote. Il publie les distributions par articulation et par observation, les contacts géométriques et les figures sous `outputs/ekstraklasa_3d_half2/audit_precision/historique`.

Le mode ci-dessous, déjà soumis dans le cadre de Half 2, lance les répétitions BF16, le lot 6 et la comparaison FP32 avec le même checkpoint. La production démarre dans la même allocation après publication du rapport de validation. Les paquets de production sont indexés par leur propre empreinte, qui inclut la recette numérique, les entrées préparées, le GPU et le logiciel.

~~~bash
sbatch --time=1-00:00:00 scripts/ekstraklasa_3d/campaign_sam.sh configs/ekstraklasa_3d/half2.json --precheck
~~~

Après une interruption du calcul et si le précontrôle a validé le déploiement, relancer le script avec le même chemin de configuration et la durée requise. L’argument de précontrôle peut être omis pour reprendre la configuration et les résultats déjà validés. Soumettre l’export avec une dépendance `afterok` sur la tentative GPU correspondante. Le journal de suivi et les commandes de la tentative en cours se trouvent dans `outputs/ekstraklasa_3d_half2/audit_precision/rapport.md`.

### Déploiement approuvé et visualisations

Avec le Python `ball_traj`, `python -m experiments.ekstraklasa_3d.campaign_release --audit <répertoire>` rejoue la décision sauvegardée et teste la publication sur CPU. L’option `--publish` écrit la configuration de production après ce contrôle. Le worker GPU compare à nouveau l’empreinte complète sur la L40S allouée.

L’export intégral vérifie les reçus de tous les chunks SAM et les fichiers attendus avant le raffinement. Il rapproche ensuite les clés source, Parquet et Zarr et vérifie les sommes de contrôle. Le rapport figure dans `outputs/ekstraklasa_3d_half2/rapport_final.md` et les statistiques dans `metrics/production_half2.json`. Les aperçus par défaut couvrent trois extraits de trois secondes à 25 Hz. Les profondeurs sous Z = 0 sont comptabilisées par articulation, par observation et par racine.

~~~bash
bash scripts/ekstraklasa_3d/visualiser_half2.sh configs/ekstraklasa_3d/half2.json --start-frame 36000 --frames 75
~~~

## Première mi-temps

Les sources broadcast se trouvent sous `../data/ekstraklasa/half_1`. Le projet écrit les données préparées et les résultats sous `outputs/ekstraklasa_3d_half1`. La configuration signe ces entrées et réutilise le checkpoint ainsi que les paramètres numériques et temporels validés sur Half 2. La préparation CPU vérifie le décodage, les timestamps, les caméras et les annotations. Elle publie `configs/source_half1.json` dans le dossier de résultats.

Le contrôle CPU 866914 a vérifié les 67 900 images à 25 Hz, les 67 frontières et les 1 412 522 détections de joueurs et gardiens. Sur 15 repères mesurés, l’écart médian est de 2,48 px. Le suivi, son raccord entre chunks et la publication des clés ont été testés sur 24 images. La projection à partir du débit L40S audité sur Half 2 est de 15,0 h GPU, ou 18,8 h avec 20 % de réserve. Le suivi et l’export s’exécutent sur CPU.

Lancer depuis la racine du dépôt.

~~~bash
bash scripts/ekstraklasa_3d/submit_half1.sh
~~~

La commande soumet le tracking CPU historique, la production SAM sur une L40S de 48 heures et l’export Parquet/Zarr. Chaque dépendance Slurm exige le succès de l’étape précédente. Le tracking conserve les clés de toutes les détections et publie les mêmes métadonnées et indicateurs de qualité que Half 2. Une fois les tracklets prêts, la même commande peut reprendre le cache SAM de Half 1 après une interruption. L’export publie les statistiques, les vidéos de meshes projetés et le rapport final.

## Préparation de la diffusion

La [fiche dataset](release/DATASET_CARD.md) décrit les deux mi-temps et les limites des pseudo-annotations. Le [dictionnaire](release/DATA_DICTIONARY.md) documente les clés, les repères et les champs. Le [guide du Sample](release/README.md) fournit le test d’assemblage hors du cluster.

Depuis la racine du dépôt, régénérer l’archive de 30 secondes à partir de l’export validé de Half 1 avec le Python de données et le runtime Zarr utilisé pour la campagne.

```bash
export PYTHONPATH="$PWD/outputs/ekstraklasa_3d_pilot/runtime:$PWD/src:$PWD"
python -m experiments.ekstraklasa_3d.release_sample
```

L’archive est écrite dans `outputs/ekstraklasa_3d_release/ekstraklasa-3d-sample-30s.zip`. Les poses et les paramètres MHR sont accessibles séparément dans l’archive.
