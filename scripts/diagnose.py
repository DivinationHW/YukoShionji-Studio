from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings
from app.engines.models import ModelEngine
from app.media.ffmpeg import find_binary


def main() -> None:
    cfg = Settings()
    cfg.prepare()
    engine = ModelEngine(cfg.models, cfg.cache)
    info = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "ffmpeg": find_binary("ffmpeg"),
        "ffprobe": find_binary("ffprobe"),
        "disk_free_gib": round(shutil.disk_usage(cfg.workspace).free / (1024**3), 2),
        **engine.diagnostics(),
    }
    print(json.dumps(info, ensure_ascii=False, indent=2))
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)


if __name__ == "__main__":
    main()
