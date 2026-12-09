# Ekstraklasa-3D · Sample de 30 secondes

Le Sample couvre les images source **13 625 à 14 374 incluses de Half 1**, soit **750 images** et **15 619 observations joueur-image**. Il traverse la frontière entre les partitions `0013` et `0014` pour tester le raccord temporel et l’association des paramètres MHR. Les identifiants source et les poses déjà calculées sont conservés.

[Fiche du match complet](DATASET_CARD.md) · [Dictionnaire de données](DATA_DICTIONARY.md)

## Tester sur son ordinateur

Décompresser l’archive, ouvrir un terminal dans `ekstraklasa-3d-sample-30s` et créer un environnement Python 3.11. Sur macOS ou Linux, exécuter les commandes suivantes.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ekstraklasa_3d.sample_demo --poses-only --plot terrain.png
python -m ekstraklasa_3d.sample_demo
```

Sous Windows, créer l’environnement avec `py -3.11 -m venv .venv`. Utiliser `.venv\Scripts\python.exe` à la place de `python` dans les trois dernières commandes.

La première lecture vérifie les poses et génère `terrain.png` avec les positions finales et le ballon triangulé lorsqu’il est disponible. La deuxième ouvre aussi `mesh_parameters/` et vérifie l’alignement des clés, les cardinalités des tenseurs et les sommes SHA-256 de chaque composant. Ces vérifications fonctionnent sur CPU avec les seules dépendances du fichier `requirements.txt`.

## Lire les annotations en Python

```python
from ekstraklasa_3d.reader import ShardedDataset

dataset = ShardedDataset("poses", load_meshes=False)
shard = dataset.for_frame(14000)
rows = shard.index(frame=14000)
joints = shard.poses["joints_final_world"].oindex[rows]  # [N, 25, 3], en mètres
camera = shard.cameras.loc[14000]  # K, R, t et homographie image–terrain
keys = shard.observations.iloc[rows][["match_id", "half_id", "file_name", "detection_id"]]
quality = shard.quality.iloc[rows]

combined = ShardedDataset("poses", mesh_root="mesh_parameters")
mhr_shard = combined.for_frame(14000)
mhr_inputs = mhr_shard.mesh_parameters(mhr_shard.index(frame=14000))
```

Les deux dossiers peuvent rester côte à côte. Pour matérialiser un seul dossier et le vérifier, exécuter également les commandes ci-dessous.

```bash
python -c "from shutil import copytree; copytree('poses', 'assembled', dirs_exist_ok=True); copytree('mesh_parameters', 'assembled', dirs_exist_ok=True)"
python -m ekstraklasa_3d.sample_demo --poses-root assembled --mesh-root assembled
```

## Reconstruire trois meshes sur CPU

Installer PyTorch pour sa plateforme et récupérer le fichier `assets/mhr_model.pt` via le dépôt officiel Meta. Le lecteur vérifie son SHA-256 avant de l’ouvrir. Le poids complet de SAM et la vidéo source ne sont pas nécessaires. [Installation de PyTorch](https://pytorch.org/get-started/locally/) · [Dépôt Meta SAM 3D Body](https://huggingface.co/facebook/sam-3d-body-dinov3)

```bash
python -m ekstraklasa_3d.sample_demo --frame 14000 --mhr-asset /chemin/vers/mhr_model.pt
```

Le fichier `meshes.npz` contient `vertices_world` en mètres, `faces` et les identifiants des observations reconstruites. `--mesh-output` permet de choisir le chemin de sortie. L’empreinte attendue de l’asset est `352e271a6c42729c68554ceaea0c955e866970160c31e35506d782dc0f7377bc`.
