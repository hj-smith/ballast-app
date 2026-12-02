"""生成 Ballast（压舱石）矢量 SVG 与多分辨率 Windows .ico 品牌图标。

视觉语言：
- 深墨绿圆底（#0E6E50 → #094D38 柔和径向层次，外沿微金边）
- 暗金/暖金压舱石锚点与精密刻度环（#C9963B / #E5C274 / #B68228）
- 超采样 4x 抗锯齿渲染，打包 16/24/32/48/64/128/256 px 完整 PNG-in-ICO，
  确保在 16x16 系统托盘、任务栏和 256x256 桌面图标下都清晰锐利。
"""
from __future__ import annotations

import io
import math
import struct
from pathlib import Path
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ICO_SIZES = (16, 24, 32, 48, 64, 128, 256)

SVG_SOURCE = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
  <defs>
    <radialGradient id="bg" cx="38%" cy="30%" r="72%">
      <stop offset="0%" stop-color="#148662"/>
      <stop offset="58%" stop-color="#0E6E50"/>
      <stop offset="100%" stop-color="#084834"/>
    </radialGradient>
    <linearGradient id="gold" x1="20%" y1="15%" x2="80%" y2="85%">
      <stop offset="0%" stop-color="#EDD08A"/>
      <stop offset="50%" stop-color="#C8953A"/>
      <stop offset="100%" stop-color="#9E6E1E"/>
    </linearGradient>
  </defs>
  <circle cx="128" cy="128" r="118" fill="url(#bg)"/>
  <circle cx="128" cy="128" r="110" fill="none" stroke="#E5C274" stroke-opacity="0.38" stroke-width="2.5"/>
  <!-- 精密刻度（北/东/南/西主刻 + 8 副刻） -->
  <g stroke="#E5C274" stroke-linecap="round">
    <line x1="128" y1="24" x2="128" y2="38" stroke-width="4" stroke-opacity="0.9"/>
    <line x1="128" y1="218" x2="128" y2="232" stroke-width="4" stroke-opacity="0.9"/>
    <line x1="24" y1="128" x2="38" y2="128" stroke-width="4" stroke-opacity="0.9"/>
    <line x1="218" y1="128" x2="232" y2="128" stroke-width="4" stroke-opacity="0.9"/>
  </g>
  <!-- 压舱石锚环与主轴 -->
  <circle cx="128" cy="68" r="14" fill="none" stroke="url(#gold)" stroke-width="10"/>
  <line x1="128" y1="82" x2="128" y2="192" stroke="url(#gold)" stroke-width="12" stroke-linecap="round"/>
  <line x1="88" y1="110" x2="168" y2="110" stroke="url(#gold)" stroke-width="10" stroke-linecap="round"/>
  <!-- 压舱弧底（稳重平衡弧 + 两侧锚爪） -->
  <path d="M68 152 C74 188, 102 200, 128 200 C154 200, 182 188, 188 152"
        fill="none" stroke="url(#gold)" stroke-width="13" stroke-linecap="round"/>
  <polygon points="68,140 54,162 80,162" fill="url(#gold)"/>
  <polygon points="188,140 176,162 202,162" fill="url(#gold)"/>
  <!-- 中心压舱菱形稳锚点 -->
  <polygon points="128,128 140,144 128,160 116,144" fill="#F6F2EA"/>
</svg>
"""


def _lerp_color(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def render_icon(size: int) -> Image.Image:
    """以 4x 超采样绘制高质量 Ballast 图标，再按尺寸细节优化缩放。"""
    scale = 4 if size <= 64 else 2
    canvas = size * scale
    img = Image.new("RGBA", (canvas, canvas), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    cx = cy = canvas / 2.0
    r_outer = canvas * 0.465

    # 1. 深墨绿径向渐变圆底（逐环绘制，柔和立体感）
    c_highlight = (20, 134, 98)   # #148662
    c_mid = (14, 110, 80)         # #0E6E50
    c_deep = (8, 72, 52)          # #084834

    steps = max(24, canvas // 4)
    for i in range(steps, 0, -1):
        frac = i / steps
        if frac > 0.55:
            col = _lerp_color(c_mid, c_deep, (frac - 0.55) / 0.45)
        else:
            col = _lerp_color(c_highlight, c_mid, frac / 0.55)
        rr = r_outer * frac
        # 光源微偏左上，营造细腻材质感
        ox = cx - r_outer * 0.10 * (1.0 - frac)
        oy = cy - r_outer * 0.14 * (1.0 - frac)
        draw.ellipse((ox - rr, oy - rr, ox + rr, oy + rr), fill=(*col, 255))

    # 裁剪到标准正圆，避免渐变偏移溢出
    mask = Image.new("L", (canvas, canvas), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.ellipse((cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer), fill=255)
    clipped = Image.new("RGBA", (canvas, canvas), (0, 0, 0, 0))
    clipped.paste(img, (0, 0), mask)
    img = clipped
    draw = ImageDraw.Draw(img)

    gold_bright = (237, 208, 138, 255)  # #EDD08A
    gold_main = (204, 152, 58, 255)     # #CC983A
    gold_ring = (229, 194, 116, 125)
    ivory = (246, 242, 234, 255)        # #F6F2EA

    # 2. 内沿微金刻度环（小尺寸 16px 下弱化细刻度，保主体清晰）
    r_ring = r_outer * 0.92
    ring_w = max(1, int(round(canvas * 0.012)))
    if size >= 24:
        draw.ellipse((cx - r_ring, cy - r_ring, cx + r_ring, cy + r_ring), outline=gold_ring, width=ring_w)

    # 12 点钟刻度线（四主向 + 八副向）
    if size >= 32:
        for idx in range(12):
            ang = math.radians(idx * 30 - 90)
            is_major = (idx % 3 == 0)
            r1 = r_outer * (0.79 if is_major else 0.85)
            r2 = r_outer * 0.90
            x1, y1 = cx + r1 * math.cos(ang), cy + r1 * math.sin(ang)
            x2, y2 = cx + r2 * math.cos(ang), cy + r2 * math.sin(ang)
            tw = max(1, int(round(canvas * (0.018 if is_major else 0.009))))
            tc = gold_bright if is_major else (229, 194, 116, 145)
            draw.line((x1, y1, x2, y2), fill=tc, width=tw)

    # 3. 金色压舱石锚形标志（小尺寸适当加粗，确保 16x16 极高辨识度）
    boost = 1.28 if size <= 24 else 1.0
    stem_w = max(2, int(round(canvas * 0.052 * boost)))
    bar_w = max(2, int(round(canvas * 0.044 * boost)))
    arc_w = max(2, int(round(canvas * 0.056 * boost)))

    # 顶部锚环
    ring_cy = cy - canvas * 0.23
    ring_r = canvas * 0.058 * (1.1 if size <= 24 else 1.0)
    ring_stroke = max(2, int(round(canvas * 0.036 * boost)))
    draw.ellipse(
        (cx - ring_r, ring_cy - ring_r, cx + ring_r, ring_cy + ring_r),
        outline=gold_bright,
        width=ring_stroke,
    )

    # 中央立轴
    stem_top = ring_cy + ring_r - ring_stroke * 0.2
    stem_bot = cy + canvas * 0.245
    draw.line((cx, stem_top, cx, stem_bot), fill=gold_main, width=stem_w)
    # 立轴高光细线
    if size >= 48:
        draw.line((cx - stem_w * 0.16, stem_top + stem_w * 0.2, cx - stem_w * 0.16, stem_bot - stem_w * 0.2),
                  fill=gold_bright, width=max(1, stem_w // 4))

    # 水平平衡横杆
    bar_y = cy - canvas * 0.075
    bar_half = canvas * 0.155
    draw.line((cx - bar_half, bar_y, cx + bar_half, bar_y), fill=gold_bright, width=bar_w)
    # 横杆两端小圆帽
    cap_r = bar_w / 2.0
    for bx in (cx - bar_half, cx + bar_half):
        draw.ellipse((bx - cap_r, bar_y - cap_r, bx + cap_r, bar_y + cap_r), fill=gold_bright)

    # 底部平衡弧（压舱石 U 形弧，按精确几何参数绘制，保证锚爪无缝衔接）
    arc_cx = cx
    arc_cy = cy + canvas * 0.085
    arc_rx = canvas * 0.240
    arc_ry = canvas * 0.165
    arc_bbox = (arc_cx - arc_rx, arc_cy - arc_ry, arc_cx + arc_rx, arc_cy + arc_ry)
    start_deg, end_deg = 12, 168
    draw.arc(arc_bbox, start=start_deg, end=end_deg, fill=gold_main, width=arc_w)
    if size >= 32:
        inner_off = arc_w * 0.22
        inner_bbox = (
            arc_cx - arc_rx + inner_off,
            arc_cy - arc_ry + inner_off,
            arc_cx + arc_rx - inner_off,
            arc_cy + arc_ry - inner_off,
        )
        draw.arc(inner_bbox, start=start_deg + 4, end=end_deg - 4, fill=gold_bright, width=max(1, arc_w // 3))

    # 弧两端沿切线方向无缝衔接锚爪
    fluke_len = canvas * 0.090 * (1.15 if size <= 24 else 1.0)
    fluke_half_w = canvas * 0.052 * (1.15 if size <= 24 else 1.0)
    for deg, sign in ((end_deg, -1.0), (start_deg, 1.0)):
        rad = math.radians(deg)
        # 弧中心线端点（略内缩半个线宽）
        rx_mid = arc_rx - arc_w * 0.45
        ry_mid = arc_ry - arc_w * 0.45
        px = arc_cx + rx_mid * math.cos(rad)
        py = arc_cy + ry_mid * math.sin(rad)
        # 向上外展的切线方向
        tx = sign * 0.28
        ty = -0.96
        t_norm = math.hypot(tx, ty)
        tx /= t_norm
        ty /= t_norm
        nx, ny = -ty, tx
        tip = (px + tx * fluke_len * 0.82, py + ty * fluke_len * 0.82)
        base_c = (px - tx * fluke_len * 0.34, py - ty * fluke_len * 0.34)
        left_pt = (base_c[0] + nx * fluke_half_w, base_c[1] + ny * fluke_half_w)
        right_pt = (base_c[0] - nx * fluke_half_w, base_c[1] - ny * fluke_half_w)
        draw.polygon([tip, left_pt, right_pt], fill=gold_bright)

    # 底部正中压舱石暖象牙菱形锚点（嵌入立轴中心）
    dm_cy = cy + canvas * 0.075
    dm_rx = canvas * 0.042 * (1.15 if size <= 24 else 1.0)
    dm_ry = canvas * 0.058 * (1.15 if size <= 24 else 1.0)
    draw.polygon(
        [
            (cx, dm_cy - dm_ry),
            (cx + dm_rx, dm_cy),
            (cx, dm_cy + dm_ry),
            (cx - dm_rx, dm_cy),
        ],
        fill=ivory,
    )

    return img.resize((size, size), Image.Resampling.LANCZOS)


def build_ico(images: list[Image.Image], output_path: Path) -> None:
    """将多分辨率 PNG 帧打包为标准 Windows ICO 文件。"""
    png_blobs: list[tuple[int, int, bytes]] = []
    for im in images:
        buf = io.BytesIO()
        im.save(buf, format="PNG", optimize=True)
        png_blobs.append((im.width, im.height, buf.getvalue()))

    header = struct.pack("<HHH", 0, 1, len(png_blobs))
    dir_entries = bytearray()
    offset = 6 + 16 * len(png_blobs)

    for w, h, blob in png_blobs:
        bw = 0 if w >= 256 else w
        bh = 0 if h >= 256 else h
        dir_entries.extend(struct.pack("<BBBBHHII", bw, bh, 0, 0, 1, 32, len(blob), offset))
        offset += len(blob)

    with output_path.open("wb") as f:
        f.write(header)
        f.write(dir_entries)
        for _, _, blob in png_blobs:
            f.write(blob)


def main() -> None:
    (HERE / "ballast.svg").write_text(SVG_SOURCE, encoding="utf-8")
    frames = [render_icon(s) for s in ICO_SIZES]
    frames[-1].save(HERE / "ballast_256.png", format="PNG", optimize=True)
    ico_path = HERE / "ballast.ico"
    build_ico(frames, ico_path)
    print(f"Generated {ico_path} ({ico_path.stat().st_size} bytes, sizes={ICO_SIZES})")


if __name__ == "__main__":
    main()
