# Campagne d'amélioration TCN / Transformer

Le manifeste [improvements_v1.yaml](../../configs/temporal_campaign/improvements_v1.yaml) décrit une campagne indépendante de `matched_v1`. Les nouveaux modules restent dans `experiments/temporal_campaign` ; les données préparées et les résultats sont écrits dans `data/temporal_campaign/temporal_improvements_v1` et `outputs/temporal_campaign/temporal_improvements_v1`.

## Lancement

Depuis la racine du dépôt, vérifier d'abord les ressources, les variantes et l'adresse de notification dans le manifeste. La commande suivante active l'environnement existant `cv_train_clean`, fige les sources et affiche toutes les commandes `sbatch`, sans soumettre de job ni envoyer de mail :

```bash
bash scripts/temporal_campaign/submit_campaign.sh --dry-run
```

Pour soumettre toute la campagne :

```bash
mkdir -p slurms
sbatch scripts/temporal_campaign/submit_campaign.sh
```

Le petit job de soumission réserve un CPU pendant au plus 30 minutes et enregistre les identifiants Slurm à mesure qu'ils sont obtenus. Les tâches suivantes utilisent le manifeste et les sources figés dans le dossier de sortie. Un lancement depuis un environnement déjà activé peut aussi passer directement par la CLI :

```bash
PYTHONPATH=.:src python -m experiments.temporal_campaign submit --manifest configs/temporal_campaign/improvements_v1.yaml --dry-run
```

Pour utiliser un autre manifeste, passer `--manifest /chemin/absolu/campagne.yaml` au script ou à la CLI. Les mêmes arguments fonctionnent après `sbatch scripts/temporal_campaign/submit_campaign.sh`.

## Étapes et sélection

La chaîne de dépendances est :

```text
prepare
  → pilot-a → contrôle A → select-a
  → pilot-b → contrôle B → select-b
  → pilot-c → contrôle C → select-c
  → pilot-d → contrôle D → select
  → final   → contrôle final → aggregate
```

| Étape | Entraînements par défaut | Comparaisons |
| --- | ---: | --- |
| A | 9 | TCN/Transformer : référence, position physique, root en entrée, combinaison ; contrôle MLP |
| B | 4 | Ajout de la vitesse, puis vitesse + accélération sur le meilleur socle A |
| C | 3 | Transformer sinusoidal, biais relatif, biais relatif + attention locale |
| D | 13 | Pondération centrale, décalage aléatoire, cohérence entre fenêtres, TCN 81 frames, frame encoder préentraîné, masque observable, caméra à échelle physique |
| Finals | 45 | MLP, TCN/Transformer de référence et TCN/Transformer améliorés, trois seeds et trois folds |

Les recettes sont choisies sur la validation. Les pilotes n'évaluent pas le test. Les finals entraînent à nouveau les contrôles et les recettes retenues sur les seeds `1235`, `2027` et `31415`, avec les folds `eng_fra`, `arg_cro` et `fra_mor`. Les résultats sont comparés avant et après filtrage, les filtres étant réglés sur validation pour chaque checkpoint.

Les variantes D sont comparées séparément au meilleur socle précédent ; elles ne sont pas toutes cumulées automatiquement. Le manifeste permet aussi d'activer les méthodes optionnelles documentées dans `campaign.wave_d` : encodeur structuré, ablations caméra, pertes 3D/reprojection, normalisation TCN et suppression du ground intersection. Leur ajout augmente le budget ; utiliser un nouveau nom de campagne après tout changement du manifeste figé.

## Ressources et budget

Par défaut, les tâches d'entraînement demandent une `L40S` dans `GPU_Compute`, quatre CPU et 24 Go. Les plafonds de temps sont de trois heures d'entraînement dans un job pilote de quatre heures, puis de 6,5 heures d'entraînement dans un job final de huit heures. Le temps restant sert à l'évaluation et au réglage des filtres. Le préentraînement du frame encoder est inclus dans le plafond du run concerné.

La réservation maximale des jobs GPU par défaut est de **476 GPU-heures** pour 74 entraînements (29 pilotes et 45 finals) ; le plafond du manifeste est de 480 GPU-heures. Les plafonds cumulés d'entraînement sont de 379,5 heures. Ces valeurs sont des limites de réservation, pas une mesure de consommation GPU. Avec une concurrence de un, la campagne peut durer plusieurs semaines, selon les arrêts anticipés et la file du cluster.

La préparation, les sélections, les contrôles de fin de phase et l'agrégation demandent uniquement des CPU, même lorsque leur partition s'appelle `GPU_Compute`. Une partition CPU peut être configurée dans `slurm.cpu_partition`. Le manifeste expose aussi `slurm.concurrency`, `cpus_per_task`, `mem`, `gres`, `account`, `qos`, `constraint` et les surcharges `slurm.stages.<étape>`. Les limites d'entraînement et les durées des jobs GPU se règlent dans `campaign.budget` ; une surcharge GPU `time` différente de `job_hours` est refusée pour conserver une borne de réservation exacte. Les durées des étapes CPU restent librement configurables.

## Notifications

L'adresse par défaut est **simonkhan160@gmail.com**, reprise des scripts existants et modifiable dans `notifications.email` avant de figer la campagne.

Slurm reçoit `--mail-type=END,FAIL` pour :

- la fin de la préparation ;
- la fin de chacune des vagues A, B, C et D, puis des entraînements finaux ;
- la fin de chacune des sélections ;
- la fin de l'agrégation.

Les arrays n'envoient aucun mail par tâche. Un job CPU de contrôle démarre après la terminaison de chaque array (`afterany`), vérifie que tous les runs attendus et leurs artefacts sont valides, puis réussit ou échoue avec un diagnostic. L'étape suivante dépend de la réussite de ce contrôle. Les dépendances impossibles sont annulées par Slurm grâce à `--kill-on-invalid-dep=yes`.

Les mails sont les notifications natives de Slurm : ils indiquent le nom de l'étape et sa réussite ou son échec. Les détails et métriques restent dans les fichiers de sortie. Leur livraison dépend du service de mail configuré sur le cluster ; la campagne ne teste pas cet envoi pendant son développement et ne dispose d'aucun secret SMTP.

## Suivi et reprise

Les logs de chaque étape sont dans `outputs/temporal_campaign/temporal_improvements_v1/slurm/`. Les états par run sont dans `states/`, les décisions dans `selections/`, et les journaux de soumission dans `submissions/`. `submission.json` recense la dernière soumission réelle ; `submission_dry_run.json` décrit la dernière simulation.

**`status: submitted` décrit la soumission, pas la fin des entraînements.** L'agrégation et les états des runs indiquent l'avancement réel.

```bash
squeue --me
```

Pour reprendre après une interruption, une erreur ou des artefacts manquants, attendre la fin des jobs encore actifs de cette campagne, puis :

```bash
sbatch scripts/temporal_campaign/submit_campaign.sh --resume
```

La reprise soumet uniquement les indices dont la terminaison et les artefacts ne sont pas valides. Elle relance les étapes CPU de vérification/sélection/agrégation. Un verrou empêche les soumissions concurrentes ; les identifiants journalisés et les commentaires Slurm servent à détecter les jobs déjà actifs, y compris après un arrêt brutal du processus de soumission. Si la file Slurm ne peut pas être vérifiée, aucun nouveau job n'est soumis.

Le manifeste et les sources sont copiés lors de la création du plan dans `manifest_used.yaml`, `source/` et `source_snapshot.zip`. Les jobs importent uniquement cette copie. Les modifications ultérieures du dépôt ne modifient pas une campagne déjà figée ; une nouvelle expérience doit avoir un autre `campaign_name` et, si nécessaire, un autre dossier d'initialisations brutes.

## Vérification locale

```bash
PYTHONPATH=.:src python -B -m unittest discover -s tests -p 'test_temporal_campaign*.py' -v
for script in scripts/temporal_campaign/*.sh; do bash -n "$script" || exit; done
```

Les tests de soumission simulent Slurm : ils vérifient les dépendances, la granularité des mails, la reprise, la journalisation et l'exécution d'un wrapper depuis la copie temporaire utilisée par Slurm, sans réserver de ressources.
