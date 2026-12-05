#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 tools/threejs-video 打成 dist/threejs-video-<版本>.zip。

    python tools/threejs-video/build_package.py

只做两件事：按白名单复制到临时目录，再 zip。不会把 __pycache__、测试输出、
原本的 zip 或开发脚本打进去。
"""
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parents[1]
DIST = ROOT / "dist"
VERSION = (SRC / "VERSION").read_text("utf-8").strip()
NAME = "threejs-video-%s" % VERSION

INCLUDE = [
    "make_video.py",
    "README.md",
    "VERSION",
    "LICENSE-three.txt",
    "make-video.bat",
    "doctor.bat",
    "selftest.bat",
    "examples/8hole-gate.bat",
    "examples/large-deck-4k.bat",
    "viewer/index.html",
    "viewer/app.js",
    "viewer/three.min.js",
]


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    missing = [p for p in INCLUDE if not (SRC / p).is_file()]
    if missing:
        print("缺少文件: " + ", ".join(missing))
        return 1

    stage = DIST / "_stage" / NAME
    if stage.exists():
        shutil.rmtree(stage)
    for rel in INCLUDE:
        dst = stage / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rel.lower().endswith(".bat"):
            # cmd.exe 要求 .bat 是 CRLF；仓库里用 LF 编辑过也能正常打包
            text = (SRC / rel).read_text("utf-8")
            text = text.replace("\r\n", "\n").replace("\n", "\r\n")
            with open(str(dst), "w", encoding="utf-8", newline="") as f:
                f.write(text)
        else:
            shutil.copy2(str(SRC / rel), str(dst))

    DIST.mkdir(parents=True, exist_ok=True)
    out = DIST / (NAME + ".zip")
    if out.exists():
        out.unlink()
    with zipfile.ZipFile(str(out), "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                z.write(str(p), str(Path(NAME) / p.relative_to(stage)))

    shutil.rmtree(DIST / "_stage", ignore_errors=True)

    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print("打包完成: %s" % out)
    print("大小    : %.2f MB" % (out.stat().st_size / 1024 / 1024))
    print("文件数  : %d" % len(INCLUDE))
    print("sha256  : %s" % digest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
