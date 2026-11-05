"""
Freeze the EverMemBench-Dynamic snapshot used as regression baseline.

FASE 0 (workboard card 0566d45d, plan GO C-Híbrido 27-oct): EverMem interno
congelado como regresión. Puebla el cache local (via fetch) para todos los
topics × kinds, copia los JSON a benchmarks/frozen/ y escribe MANIFEST.json
(sha256, bytes, source URL, fecha). evermem.py prefiere frozen/ salvo
XM_EVERMEM_NO_FROZEN=1.

Uso: .venv/bin/python freeze_evermem.py
"""
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import evermem
from common import DATA_DIR

FROZEN_DIR = Path(__file__).parent / "frozen"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    FROZEN_DIR.mkdir(exist_ok=True)
    manifest = {
        "frozenAtUtc": datetime.now(timezone.utc).isoformat(),
        "source": evermem.BASE_URL,
        "files": {},
    }
    pairs = [("dialogue", t) for t in evermem.TOPICS] + [("qa", t) for t in evermem.TOPICS]
    for kind, topic in pairs:
        evermem.fetch(topic, kind)  # puebla cache (descarga si falta)
        src = DATA_DIR / f"evermem_{kind}_{topic}.json"
        dst = FROZEN_DIR / src.name
        shutil.copy2(src, dst)
        fname = "dialogue.json" if kind == "dialogue" else f"qa_{topic}.json"
        manifest["files"][dst.name] = {
            "sha256": sha256(dst),
            "bytes": dst.stat().st_size,
            "sourceUrl": f"{evermem.BASE_URL}/{topic}/{fname}",
        }
        print(f"frozen {dst.name} ({dst.stat().st_size} bytes)")
    (FROZEN_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print(f"MANIFEST: {len(manifest['files'])} files @ {manifest['frozenAtUtc']}")


if __name__ == "__main__":
    main()
