# -*- coding: utf-8 -*-
"""开源与公开发布前零泄露自动审计脚本。

只读扫描仓库源码/文档/测试及 release_staging/ 下的文本文件，若命中任何个人隐私、
私有运维地址、绝对路径、压制组名称或常见明文密钥模式，立即以非零状态码报错退出。
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent

# 忽略本地运行环境与只读原始资产目录
SKIP_DIR_NAMES = {
    ".git",
    ".venv",
    ".venv-gsv",
    ".venv-purify",
    ".venv-sbv2",
    ".pytest_cache",
    "node_modules",
    "dist",
    "bin",
    "obj",
    "__pycache__",
    "data",
    "runs",
    "vendor",
}

TEXT_EXTENSIONS = {
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".html",
    ".css",
    ".md",
    ".txt",
    ".json",
    ".jsonl",
    ".csv",
    ".list",
    ".yaml",
    ".yml",
    ".toml",
    ".ps1",
    ".bat",
    ".cs",
    ".csproj",
}

FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("personal_email_gmail", re.compile(r"[A-Za-z0-9._%+-]+@gmail\.com", re.I)),
    ("private_domain_ednd", re.compile(r"ednd\.top", re.I)),
    ("private_ip_sg", re.compile(r"3\.1\.131\.211")),
    ("private_lan_ip", re.compile(r"\b10\.0\.(?:10|20)\.\d{1,3}\b")),
    ("ssh_singapore", re.compile(r"\bssh\s+singapore\b|\bscp\s+.*singapore", re.I)),
    ("private_proxy_path", re.compile(r"/opt/cli-proxy-api|8317/v1")),
    ("internal_model_alias", re.compile(r"gpt-6\.2", re.I)),
    ("fansub_or_ripper_group", re.compile(r"VCB-Studio|澄空|华盟|LACM-\d+|LASA-\d+|LASM-\d+", re.I)),
    ("win_abs_project_path", re.compile(r"E:\\\\?AI\\\\?ShionjiYukoAudio", re.I)),
    ("win_abs_user_path", re.compile(r"C:\\\\?Users\\\\?DivinationHW", re.I)),
    ("api_key_token_prefix", re.compile(r"\b(?:gho|hf)_[A-Za-z0-9]{16,}|\bsk-[A-Za-z0-9_-]{20,}")),
]


def scan_tree(root: Path, include_staging: bool = True) -> list[tuple[str, int, str, str]]:
    hits: list[tuple[str, int, str, str]] = []
    root_resolved = root.resolve()
    for dirpath, dirnames, filenames in os.walk(root_resolved):
        rel_dir = Path(dirpath).relative_to(root_resolved)
        # 就地剪枝跳过大体积运行环境与只读原始资产目录
        pruned: list[str] = []
        for d in sorted(dirnames):
            if d in SKIP_DIR_NAMES:
                continue
            if not include_staging and rel_dir == Path(".") and d == "release_staging":
                continue
            pruned.append(d)
        dirnames[:] = pruned

        for fname in sorted(filenames):
            if fname == "verify_sanitized.py":
                continue
            path = Path(dirpath) / fname
            if path.suffix.lower() not in TEXT_EXTENSIONS:
                continue
            try:
                if path.stat().st_size > 15 * 1024 * 1024:
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue

            rel_str = path.relative_to(root_resolved).as_posix()
            for line_no, line in enumerate(text.splitlines(), 1):
                for rule_name, regex in FORBIDDEN_PATTERNS:
                    if regex.search(line):
                        snippet = line.strip()
                        if len(snippet) > 140:
                            snippet = snippet[:137] + "..."
                        hits.append((rel_str, line_no, rule_name, snippet))
    return hits


def main() -> int:
    parser = argparse.ArgumentParser(description="扫描仓库源码与发布 Staging 目录是否存在敏感信息残留")
    parser.add_argument("--no-staging", action="store_true", help="仅扫描主仓库源码与文档，跳过 release_staging")
    args = parser.parse_args()

    hits = scan_tree(ROOT_DIR, include_staging=not args.no_staging)
    if hits:
        print(f"[FAIL] 检测到 {len(hits)} 处潜在敏感信息或绝对路径残留:", file=sys.stderr)
        for rel_str, line_no, rule_name, snippet in hits:
            print(f"  - {rel_str}:{line_no} [{rule_name}] {snippet}", file=sys.stderr)
        return 1

    print("[OK] 脱敏审计通过：0 条隐私、私有域名/IP、绝对路径、压制组或明文密钥残留。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
