"""Fingerprint the original video and the local SAM inference code and assets."""

import argparse

from .common import DEFAULT_CONFIG, ROOT, load_config, sha256, write_json


def signatures(cfg):
    files = {
        "video": cfg["video"],
        "checkpoint": cfg["sam_model"] / "model.ckpt",
        "model_config": cfg["sam_model"] / "model_config.yaml",
        "mhr_asset": cfg["sam_model"] / "assets/mhr_model.pt",
        "fifa_adapter": cfg["fifa_repo"] / "preprocess_seq.py",
    }
    for directory in ("sam_3d_body/sam_3d_body", "dinov3/dinov3"):
        for path in sorted((cfg["fifa_repo"] / directory).rglob("*.py")):
            files[str(path.relative_to(cfg["fifa_repo"]))] = path
    for name in ("sam.py", "video.py"):
        files[name] = ROOT / "experiments/ekstraklasa_3d" / name
    return {
        name: {"sha256": sha256(path), "bytes": path.stat().st_size, "path": str(path)}
        for name, path in files.items()
    }


def main(cfg):
    write_json(cfg["output"] / "configs/sam_files.json", signatures(cfg))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    main(load_config(parser.parse_args().config))
