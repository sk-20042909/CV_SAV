import yaml
import os


def load_spring_config(path="config/springs.yaml"):
    """Load spring tolerance configuration from YAML file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Spring config not found: {path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    for name, spec in config.items():
        if "od_range" not in spec or "height_range" not in spec:
            raise ValueError(f"Spring '{name}' missing od_range or height_range")
        od = spec["od_range"]
        ht = spec["height_range"]
        if len(od) != 2 or od[0] >= od[1]:
            raise ValueError(f"Spring '{name}' has invalid od_range: {od}")
        if len(ht) != 2 or ht[0] >= ht[1]:
            raise ValueError(f"Spring '{name}' has invalid height_range: {ht}")

    return config


def load_settings(path="config/settings.yaml"):
    """Load application settings from YAML file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Settings file not found: {path}")

    with open(path, "r") as f:
        return yaml.safe_load(f)
