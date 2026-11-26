from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

VAD_DEFAULTS = {
    "threshold": 0.40,
    "min_speech_ms": 250,
    "min_silence_ms": 350,
    "pad_ms": 200,
    "max_speech_seconds": 10.5,
    "merge_gap_ms": 1500,
    "use_vocal_separation": True,
}

DEFAULT_SETTINGS = {
    "theme": "dark",
    "device_mode": "auto",
    "speaker_batch_size": 8,
    "transcribe_min_score": 0.45,
    "proxy_height": 540,
    "ost_library_dir": str(ROOT / "runs" / "ost_reference"),
    "vad": VAD_DEFAULTS,
}

MEDIA_EXTENSIONS = frozenset({
    ".mkv", ".mp4", ".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg",
    ".opus", ".webm", ".mov", ".avi", ".m2ts", ".ts", ".aiff", ".wma",
})


@dataclass(frozen=True)
class Settings:
    root: Path = ROOT
    data_dir: Path = Path(os.environ.get("YUKO_DATA_DIR", str(ROOT / "data"))).resolve()
    workspace_override: Path | None = None
    exports_override: Path | None = None
    models_override: Path | None = None
    frontend_dist: Path | None = None
    host: str = "127.0.0.1"
    port: int = int(os.environ.get("YUKO_PORT", "8770"))
    cpu_workers: int = max(4, min(12, (os.cpu_count() or 4) // 2))

    @property
    def sources_dir(self) -> Path:
        return self.data_dir / "sources"

    @property
    def references_dir(self) -> Path:
        return self.data_dir / "references"

    @property
    def models(self) -> Path:
        return self.models_override or (self.data_dir / "models")

    @property
    def workspace(self) -> Path:
        return self.workspace_override or (self.data_dir / "workspace")

    @property
    def database(self) -> Path:
        return self.workspace / "studio.db"

    @property
    def episodes_dir(self) -> Path:
        return self.workspace / "episodes"

    @property
    def backups_dir(self) -> Path:
        return self.workspace / "backups"

    @property
    def cache(self) -> Path:
        """保留供声纹向量二级磁盘缓存等辅助缓存使用。"""
        return self.workspace / "cache"

    @property
    def exports(self) -> Path:
        return self.exports_override or (self.data_dir / "exports")

    @property
    def web_dist(self) -> Path:
        return self.frontend_dist or (self.root / "frontend" / "dist")

    def prepare(self) -> None:
        for folder in (self.workspace, self.episodes_dir, self.backups_dir, self.cache, self.models, self.exports):
            folder.mkdir(parents=True, exist_ok=True)
