"""snapshot.py — Gera um baseline de arquivos do projeto oculos-assistivos-mvp.

Uso:
    python monitoramento/snapshot.py

Gera:
    monitoramento/snapshot_atual.json  (baseline para comparação futura)

Execute novamente após alterações e compare os dois JSONs para ver o que mudou.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

# Diretório raiz do projeto (ajuste se executar de outro lugar)
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "monitoramento"
OUT_FILE = OUT_DIR / "snapshot_atual.json"

# Pastas/arquivos a ignorar
IGNORE_NAMES = {
    ".venv", "__pycache__", ".pytest_cache", ".git",
}

IGNORE_SUFFIXES = {".pyc", ".pyo", ".pyd", ".log"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_snapshot(root: Path) -> dict:
    files = []
    for path in sorted(root.rglob("*")):
        if path.is_dir():
            continue
        # Ignora pastas e extensões indesejadas
        parts = path.relative_to(root).parts
        if any(part in IGNORE_NAMES for part in parts):
            continue
        if path.suffix.lower() in IGNORE_SUFFIXES:
            continue

        rel = str(path.relative_to(root)).replace("\\", "/")
        try:
            stat = path.stat()
            entry = {
                "path": rel,
                "size": stat.st_size,
                "mtime": stat.st_mtime,
                "sha256": sha256_file(path),
            }
        except OSError as exc:
            entry = {
                "path": rel,
                "error": str(exc),
            }
        files.append(entry)

    return {
        "root": str(root),
        "generated_at": os.times().elapsed if hasattr(os, "times") else None,
        "file_count": len(files),
        "files": files,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    snap = build_snapshot(ROOT)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(snap, f, indent=2, ensure_ascii=False)
    print(f"Snapshot salvo em: {OUT_FILE}")
    print(f"Arquivos indexados: {snap['file_count']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
