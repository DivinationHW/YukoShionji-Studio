"""根据前端紫苑 SVG 图标生成高分屏多尺寸 Windows .ico 桌面图标。"""
from __future__ import annotations

import argparse
from pathlib import Path
from PIL import Image, ImageDraw


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT_DIR / "launcher" / "app.ico"
ICON_SIZES = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]


def render_master_icon(size: int = 1024) -> Image.Image:
    """在超采样画布上复刻 frontend/public/favicon.svg 紫苑声波图标。"""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    scale = size / 64.0

    # 圆角淡紫背景卡片与边框
    margin = round(2 * scale)
    radius = round(14 * scale)
    stroke_bg = max(1, round(2 * scale))
    draw.rounded_rectangle(
        [margin, margin, size - margin, size - margin],
        radius=radius,
        fill="#F1ECF9",
        outline="#CBBBE9",
        width=stroke_bg,
    )

    # 6 根圆头紫苑声波竖条（对应 viewBox 64 内 translate(12,12) scale(1.6667)）
    bars = [
        (2, 10, 13),
        (6, 6, 17),
        (10, 3, 21),
        (14, 8, 15),
        (18, 5, 18),
        (22, 10, 13),
    ]
    half_w = (2.2 * 1.6667 * scale) / 2.0
    for x, y1, y2 in bars:
        cx = (12.0 + x * 1.6667) * scale
        cy1 = (12.0 + y1 * 1.6667) * scale
        cy2 = (12.0 + y2 * 1.6667) * scale
        draw.rounded_rectangle(
            [cx - half_w, cy1 - half_w, cx + half_w, cy2 + half_w],
            radius=half_w,
            fill="#5B3B98",
        )
    return img


def generate_ico(output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    master = render_master_icon(1024)
    master.save(str(output_path), format="ICO", sizes=ICON_SIZES)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 YukoShionji 高清多尺寸 Windows ICO 图标")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="输出 .ico 文件路径")
    args = parser.parse_args()
    out = generate_ico(args.output.resolve())
    print(f"已生成高清图标: {out} ({out.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
