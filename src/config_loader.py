import json
import os


class ConfigLoader:
    def __init__(self, config_path: str = "config.json"):
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(config_path, "r") as f:
            self._config = json.load(f)

    def get(self, *keys):
        value = self._config
        for key in keys:
            if not isinstance(value, dict) or key not in value:
                raise KeyError(f"Config key not found: {' -> '.join(keys)}")
            value = value[key]
        return value

    def get_section(self, section: str) -> dict:
        if section not in self._config:
            raise KeyError(f"Config section '{section}' not found.")
        return self._config[section]

    @property
    def raw(self) -> dict:
        return self._config