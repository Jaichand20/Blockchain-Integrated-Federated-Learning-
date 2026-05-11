"""Config helpers for the diabetes BCFL project."""

import json
from pathlib import Path

DEFAULT_CONFIG_PATH = Path("src/default_config.json")

def project_root():
    """Returns the diabetes BCFL project folder."""
    return Path(__file__).resolve().parents[1]

def read_config(config_path=None):
    """Loads the diabetes experiment config."""
    if config_path is None:
        file_path = project_root() / DEFAULT_CONFIG_PATH
    else:
        file_path = Path(config_path)
    if not file_path.is_absolute():
        file_path = project_root() / file_path
    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    return data

def require_config_keys(data, keys, section_name):
    """Checks that a config block has the fields this run needs."""
    missing = []
    for item in keys:
        if item not in data:
            missing.append(item)
    if len(missing) > 0:
        message = "Missing config keys in " + section_name + ": " + ", ".join(missing)
        raise ValueError(message)

def require_section_keys(data, section_key, keys):
    """Checks one named config section, such as training or blockchain."""
    require_config_keys(data, [section_key], "config")
    section = data[section_key]
    if not isinstance(section, dict):
        message = "Config section must be an object: " + section_key
        raise ValueError(message)
    require_config_keys(section, keys, section_key)

def make_project_path(path_value):
    """Turns a saved project path into an absolute path."""
    path = Path(path_value)
    if path.is_absolute():
        return path
    final_path = project_root() / path
    return final_path

def load_json(path_value):
    """Loads one saved project JSON file."""
    file_path = make_project_path(path_value)
    if not file_path.exists():
        message = "Could not find file: " + str(file_path)
        raise FileNotFoundError(message)
    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    return data

def save_json(data, path_value):
    """Saves experiment output as JSON."""
    file_path = make_project_path(path_value)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
