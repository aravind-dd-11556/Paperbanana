import re
import subprocess
import sys
import tempfile
from pathlib import Path

# Modules that must never appear in LLM-generated matplotlib code.
_BLOCKED_IMPORTS = {
    "os", "sys", "subprocess", "shutil", "socket", "requests",
    "urllib", "http", "ftplib", "smtplib", "pathlib", "tempfile",
    "importlib", "ctypes", "multiprocessing", "threading",
}

_IMPORT_RE = re.compile(
    r"^\s*(?:import|from)\s+([\w]+)",
    re.MULTILINE,
)


def _validate_code(code: str) -> None:
    """Reject generated code that imports dangerous modules."""
    for match in _IMPORT_RE.finditer(code):
        module = match.group(1)
        if module in _BLOCKED_IMPORTS:
            raise RuntimeError(
                f"Generated code imports blocked module '{module}'. "
                "Refusing to execute for security reasons."
            )


def execute_matplotlib_code(code: str, output_path: Path, timeout: int = 30) -> Path:
    """
    Validates and injects OUTPUT_PATH into generated matplotlib code, then
    runs it in a subprocess. Raises RuntimeError on blocked imports, failure,
    or timeout.
    """
    _validate_code(code)
    injected = f'OUTPUT_PATH = r"{output_path}"\n' + code
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as tmp:
        tmp.write(injected)
        tmp_path = Path(tmp.name)

    try:
        result = subprocess.run(
            [sys.executable, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Matplotlib code execution failed:\n"
                f"STDOUT: {result.stdout}\n"
                f"STDERR: {result.stderr}"
            )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"Matplotlib code timed out after {timeout}s")
    finally:
        tmp_path.unlink(missing_ok=True)

    return output_path
