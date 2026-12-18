"""compare_snapshots.py — Compara dois snapshots e reporta alterações.

Uso:
    python monitoramento/compare_snapshots.py <snapshot_anterior.json> <snapshot_atual.json>

Saída:
    - Arquivos adicionados
    - Arquivos removidos
    - Arquivos modificados (hash ou tamanho diferente)
    - Resumo da contagem de mudanças
"""

import json
import sys
from pathlib import Path


def load_snapshot(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def index_by_path(snapshot: dict) -> dict:
    return {entry["path"]: entry for entry in snapshot.get("files", [])}


def compare(old: dict, new: dict) -> dict:
    old_index = index_by_path(old)
    new_index = index_by_path(new)

    old_paths = set(old_index)
    new_paths = set(new_index)

    added = sorted(new_paths - old_paths)
    removed = sorted(old_paths - new_paths)
    common = sorted(old_paths & new_paths)

    modified = []
    for path in common:
        o = old_index[path]
        n = new_index[path]
        if o.get("sha256") != n.get("sha256") or o.get("size") != n.get("size"):
            modified.append(
                {
                    "path": path,
                    "old_size": o.get("size"),
                    "new_size": n.get("size"),
                    "old_sha256": o.get("sha256"),
                    "new_sha256": n.get("sha256"),
                }
            )
    modified.sort(key=lambda x: x["path"])

    return {
        "added": added,
        "removed": removed,
        "modified": modified,
        "summary": {
            "added_count": len(added),
            "removed_count": len(removed),
            "modified_count": len(modified),
            "total_changes": len(added) + len(removed) + len(modified),
        },
    }


def print_report(report: dict) -> None:
    print("=== RELATÓRIO DE ALTERAÇÕES ===")
    print(f"Adicionados: {report['summary']['added_count']}")
    for p in report["added"]:
        print(f"  [+] {p}")

    print(f"\nRemovidos: {report['summary']['removed_count']}")
    for p in report["removed"]:
        print(f"  [-] {p}")

    print(f"\nModificados: {report['summary']['modified_count']}")
    for m in report["modified"]:
        print(f"  [!] {m['path']}")
        print(f"       tamanho: {m['old_size']} -> {m['new_size']}")
        print(f"       sha256:  {m['old_sha256']} -> {m['new_sha256']}")

    print(f"\nTOTAL DE ALTERAÇÕES: {report['summary']['total_changes']}")


def main() -> int:
    if len(sys.argv) != 3:
        print("Uso: python compare_snapshots.py <anterior.json> <atual.json>")
        return 1

    old_path = Path(sys.argv[1])
    new_path = Path(sys.argv[2])

    if not old_path.is_file():
        print(f"Arquivo não encontrado: {old_path}")
        return 1
    if not new_path.is_file():
        print(f"Arquivo não encontrado: {new_path}")
        return 1

    old = load_snapshot(old_path)
    new = load_snapshot(new_path)
    report = compare(old, new)
    print_report(report)

    return 0 if report["summary"]["total_changes"] == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
