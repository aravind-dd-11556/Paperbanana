import os
import re
import yaml
from dotenv import load_dotenv

load_dotenv()  # loads .env from cwd (or parent dirs) into os.environ


def load_config(path: str = "config.yaml") -> dict:
    """Load config.yaml, expanding ${ENV_VAR} references from environment."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    return _resolve_env_vars(raw)


def _resolve_env_vars(obj):
    if isinstance(obj, str):
        def _replace(m):
            var = m.group(1)
            val = os.environ.get(var)
            if not val:
                raise ValueError(
                    f"Environment variable '{var}' is not set. "
                    f"Please export it before running."
                )
            return val
        return re.sub(r"\$\{(\w+)\}", _replace, obj)
    elif isinstance(obj, dict):
        return {k: _resolve_env_vars(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_resolve_env_vars(i) for i in obj]
    return obj
