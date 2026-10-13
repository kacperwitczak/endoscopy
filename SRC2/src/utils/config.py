import hashlib
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_settings(path):
    """Read a safe YAML configuration mapping (including UTF-8 BOM)."""
    path = Path(path).resolve()
    if path.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError("Config extension must be .yaml or .yml")
    import yaml

    class UniqueSafeLoader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            self.flatten_mapping(node)
            result = {}
            for key_node, value_node in node.value:
                key = self.construct_object(key_node, deep=deep)
                if key in result:
                    raise ValueError(f"Duplicate YAML key: {key}")
                result[key] = self.construct_object(value_node, deep=deep)
            return result

    config = yaml.load(path.read_text(encoding="utf-8-sig"), Loader=UniqueSafeLoader)
    if not isinstance(config, dict):
        raise ValueError("Configuration must contain a mapping at the top level")
    return config


def load_config(path):
    """Data configuration additionally resolves dataset and metadata paths."""
    config = load_settings(path)
    if set(config.get("domains", {})) != {"CE", "ENDO"}:
        raise ValueError("Data config must define CE and ENDO domains")
    for domain in config["domains"].values():
        domain["root"] = str((PROJECT_ROOT / domain["root"]).resolve())
        if not Path(domain["root"]).is_dir():
            raise ValueError(f"Dataset directory missing: {domain['root']}")
    if config.get("metadata_csv"):
        config["metadata_csv"] = str((PROJECT_ROOT / config["metadata_csv"]).resolve())
    return config


def write_yaml(path, value):
    import yaml

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        yaml.safe_dump(value, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    temporary.replace(path)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
