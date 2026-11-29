python - <<'PY'
import importlib.util
from pathlib import Path
import shutil

installed = Path(importlib.util.find_spec("sglang").origin).parent
source = Path("/workspace/python/sglang")

count = 0
for library in installed.rglob("*.so"):
    target = source / library.relative_to(installed)
    target.parent.mkdir(parents=True, exist_ok=True)
    if library.resolve() != target.resolve():
        shutil.copy2(library, target)
        count += 1

print(f"已复制 {count} 个上游扩展")
PY