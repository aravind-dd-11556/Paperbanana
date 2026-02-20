# PaperBanana — Code Review

**Stats:**
- Files Modified: 0 (no git repo)
- Files Added: 14 (entire project)
- Files Deleted: 0
- Reviewed: all source files under `paperbanana/`

---

## Issues Found

---

```
severity: critical
file: paperbanana/neet_pipeline.py
line: 310-316
issue: JSON decode failure silently marks diagram as acceptable
detail: In `_critique()`, a JSONDecodeError causes the fallback to return
        `is_acceptable: True`. This means if the VLM returns garbage JSON
        (network glitch, truncated response, model overload), the pipeline
        immediately exits the critic loop and returns whatever the current
        round image is — without any further refinement. A real decode error
        should be treated as a rejection, not an approval.
suggestion: Change the fallback to return `is_acceptable: False` with an
            empty refined_description, or re-raise the error so the caller
            handles it. At minimum, log a warning before returning the fallback.

  # current (dangerous)
  except json.JSONDecodeError:
      return {"is_acceptable": True, ...}

  # fix
  except json.JSONDecodeError as e:
      logger.warning("Critic JSON decode failed (round %d): %s", round_number, e)
      return {"is_acceptable": False, "misalignments": ["JSON decode error"],
              "connectivity_errors": [], "refined_description": ""}
```

---

```
severity: high
file: paperbanana/utils/code_executor.py
line: 12
issue: LLM-generated code is executed with an unsandboxed subprocess
detail: `execute_matplotlib_code()` runs arbitrary Python code produced by
        the LLM (qwen3-coder) using the current Python interpreter with full
        filesystem and network access. If the LLM generates malicious or
        erroneous code (e.g., `os.system(...)`, `shutil.rmtree('/')`) it
        will execute with the same privileges as the server process.
        This is a code-injection risk whenever `diagram_type == "statistical"`.
suggestion: Either:
        (a) Run the subprocess with `--isolated` flag and restrict file I/O
            using os-level restrictions (e.g., sandbox-exec on macOS).
        (b) Validate the generated code before execution: reject any import
            of `os`, `sys`, `subprocess`, `shutil`, `socket` etc.
        (c) At minimum, document clearly that this path must never be exposed
            to untrusted inputs.
```

---

```
severity: high
file: paperbanana/utils/image_utils.py
line: 26
issue: KeyError on unsupported file extension in encode_image_base64
detail: `encode_image_base64()` does a direct dict lookup on `_MEDIA_TYPES`
        with no fallback. If `path.suffix.lower()` is not in the dict (e.g.
        `.bmp`, `.tiff`, `.heic`), it raises an unhandled `KeyError` instead
        of a descriptive error. `load_reference_images()` already filters by
        `SUPPORTED_EXTENSIONS`, but `encode_image_base64` is a public utility
        that can be called independently on any path.
suggestion: Replace the raw lookup with a `.get()` and raise a clear ValueError:

  media_type = _MEDIA_TYPES.get(path.suffix.lower())
  if media_type is None:
      raise ValueError(f"Unsupported image type: {path.suffix}")
```

---

```
severity: high
file: paperbanana/neet_pipeline.py
line: 197-208
issue: `final_image_path` can be None if max_rounds is 0 or visualizer raises
detail: `final_image_path` is initialised to `None` at line 149 and only set
        inside the `for` loop. If `self.max_rounds` were ever 0 (e.g. from
        a bad config.yaml), or if `self.visualizer.run()` raises on every
        round, the loop exits and `final_image_path` remains `None`.
        `NEETOutput(diagram_path=None, ...)` is then passed to the caller,
        which in `diagram_service.py` does `Path(neet_output.diagram_path)`
        — this will crash with a TypeError because Path(None) is invalid.
suggestion: Guard after the loop:

  if final_image_path is None:
      raise RuntimeError("Visualizer produced no output after all rounds.")
```

---

```
severity: medium
file: paperbanana/pipeline.py
line: 149
issue: Same None-path issue as neet_pipeline.py for research mode
detail: `final_image_path` is initialised to `None` and returned at line 149.
        `Pipeline.run()` return type annotation is `Path`, but None can
        actually be returned. Callers in `main.py` do not guard for this.
suggestion: Add the same guard after the loop as suggested for neet_pipeline.
```

---

```
severity: medium
file: paperbanana/utils/pdf_generator.py
line: 136
issue: Header hardcodes "NEET Biology" regardless of subject
detail: `_header_footer()` writes "PaperBanana · NEET Biology" on every page.
        Since the pipeline now supports Physics and Chemistry, a Physics PDF
        will incorrectly say "NEET Biology" in the header.
suggestion: Pass `subject` (or a configurable `subtitle`) into `generate_neet_pdf`
        and thread it through to `_header_footer` via `doc` metadata or a closure.
```

---

```
severity: medium
file: paperbanana/utils/config_loader.py
line: 15
issue: Partial ${VAR} substitution inside strings is silently ignored
detail: `_resolve_env_vars` uses `re.fullmatch` which only matches if the
        ENTIRE string is `${VAR}`. A value like `"http://localhost:${PORT}/api"`
        will not be substituted — it silently returns the raw string with the
        literal `${PORT}` in it. This causes hard-to-debug runtime failures.
suggestion: Replace fullmatch with `re.sub` to handle inline substitutions:

  def _resolve_env_vars(obj):
      if isinstance(obj, str):
          def _replace(m):
              val = os.environ.get(m.group(1))
              if not val:
                  raise ValueError(f"Environment variable '{m.group(1)}' is not set.")
              return val
          return re.sub(r"\$\{(\w+)\}", _replace, obj)
      ...
```

---

```
severity: medium
file: paperbanana/agents/question_generator.py
line: 79
issue: Bare `except (KeyError, Exception)` swallows all errors silently
detail: The except clause catches `Exception` which is a superset of `KeyError`,
        making the `KeyError` redundant and masking all possible errors including
        programming errors (AttributeError, TypeError, etc.). Malformed LLM
        responses will log a warning and be silently skipped, potentially
        resulting in 0 questions returned with no obvious error to the user.
suggestion: Catch specific expected exceptions and let unexpected ones propagate:

  except KeyError as e:
      logger.warning("Skipping malformed question (missing key %s): %s", e, q)
```

---

```
severity: low
file: paperbanana/agents/retriever.py
line: 17
issue: Logger name "retriever" does not match module hierarchy
detail: All agents use short flat names ("retriever", "planner", "critic")
        instead of the standard Python logging hierarchy pattern
        (`paperbanana.agents.retriever`). This means log filtering by
        `paperbanana.*` in production won't capture agent logs.
suggestion: Use `__name__` for all loggers:
        `logger = logging.getLogger(__name__)`
        (Same issue in planner.py, stylist.py, critic.py, visualizer.py,
        question_generator.py, pipeline.py, neet_pipeline.py)
```

---

```
severity: low
file: paperbanana/neet_pipeline.py
line: 72-79
issue: Import block split by dict literal reduces readability
detail: The `_SUBJECT_PROMPTS` dict (lines 46-71) is defined before the
        `from .models.schemas import ...` block (lines 72-79). PEP 8 and
        standard Python convention require all imports at the top of the file,
        before any module-level code. This can confuse linters and IDEs.
suggestion: Move all imports to the top of the file, above `_SUBJECT_PROMPTS`.
```

---

## Summary

| Severity | Count |
|----------|-------|
| Critical | 1     |
| High     | 3     |
| Medium   | 4     |
| Low      | 2     |
| **Total**| **10**|

**Most urgent fix:** The `_critique()` silent-approve-on-JSON-error in `neet_pipeline.py:310`
— it can cause the pipeline to accept a completely wrong diagram silently.

**Most risky fix:** The `code_executor.py` unsandboxed subprocess — low exploitability
today (local use only) but must be addressed before any web-facing deployment.
