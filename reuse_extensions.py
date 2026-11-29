"""Run inside the container before setting PYTHONPATH to /workspace/python."""

import importlib.util
from pathlib import Path
import shutil


def main():
    spec = importlib.util.find_spec("sglang")
    if spec is None or spec.origin is None:
        raise RuntimeError("SGLang is not installed in this Python environment")

    installed = Path(spec.origin).parent
    source = Path("/workspace/python/sglang")
    if not source.is_dir():
        raise RuntimeError("Mount sglang-layered-kv at /workspace first")

    count = 0
    for library in installed.rglob("*.so"):
        target = source / library.relative_to(installed)
        if library.resolve() == target.resolve():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(library, target)
        count += 1

    print(f"Copied {count} upstream extensions to {source}")


if __name__ == "__main__":
    main()
