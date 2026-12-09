# Controlled Comparison of Root Refinement Strategies

Extension sans entraînement du contrôle voisins de novembre : mêmes clés, 50 Hz, stride 1, poses relatives et root-init conservés. Grilles : `configs/root_refinement/controlled_50hz.json`. Résultats : `outputs/controlled_root_refinement_benchmark/`.

Depuis la racine du dépôt, avec l'Anaconda historique :

```bash
PYTHONPATH=src:. python -m experiments.root_refinement audit
sbatch scripts/root_refinement/pilot.sh "$PWD"
# Après réussite du pilote (validation/pilot.json), le lancement ci-dessous
# soumet les trois folds et leur rapport dépendant afterok :
bash scripts/root_refinement/submit.sh "$PWD"
```

HighFreq est une partition CPU, limitée par sa QoS à un CPU par job. Les scripts la respectent. Pour une reprise sur CPU_Compute, passer explicitement `sbatch --partition=CPU_Compute --cpus-per-task=4 ...` ; le nombre de workers suit l'allocation Slurm. Ne pas modifier les jobs historiques. Les fichiers sont localisés via l'argument absolu, car Slurm exécute une copie spool.

Les paramètres sont verrouillés sur validation avant test ; aucune commande d'entraînement ne figure dans cette campagne. Le script de soumission inclut aussi un microbenchmark CPU des checkpoints existants, uniquement sur validation, puis attend les deux jobs avant le rapport. Les chunks atomiques sous `predictions/_chunks/` sont relus à la reprise ; les empreintes empêchent une réutilisation avec un autre code/grille. Les tests critiques sont rejoués dans chaque job avant calcul. Les résultats provisoires A/B tronqués sont exclus par leurs chemins explicites, sans glob d'adoption.

Consulter `experiment_plan.md`, `historical_ab_audit.md`, `smart_implementation_audit.md`, puis le rapport généré. La comparaison principale utilise le L-BFGS inspiré du papier, et distingue les différences avec le code public SMART. Les filtres locaux et offline ont des contextes différents. Le forward appris est mesuré sur des batches chauds de validation, avec un CPU et les poids existants ; les extrapolations ne sont pas un temps réel d'inférence test complète ou GPU.
