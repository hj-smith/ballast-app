"""在台式机本机生成手机配对二维码：双击运行，浏览器打开二维码页，手机 App 扫码即可连上这台电脑。"""
import json
import webbrowser

import segno

from invest.app.pages.mobile import create_code, server_name
from invest.platform.runtime.paths import DATA_ROOT

PUBLIC_URL = "https://ring.iepose.cn/invest"


def main():
    code = create_code()
    payload = {"app": "ballast", "url": PUBLIC_URL, "code": code["code"], "name": server_name()}
    qr = segno.make(json.dumps(payload, ensure_ascii=False), error="m")
    svg = qr.svg_inline(scale=8, dark="#1f2328", light="#ffffff")
    page = DATA_ROOT / "手机配对.html"
    page.write_text(f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>Ballast 手机配对</title><style>
body{{font-family:"Microsoft YaHei",sans-serif;background:#f6f4ee;color:#1f2328;display:flex;justify-content:center;padding:40px}}
.card{{background:#fff;border-radius:16px;padding:32px 40px;box-shadow:0 2px 12px #0001;max-width:520px}}
h1{{font-size:22px;margin:0 0 8px}} .code{{font-size:40px;letter-spacing:8px;font-weight:700;margin:12px 0}}
p{{line-height:1.7;color:#555}} code{{background:#f1efe8;padding:2px 6px;border-radius:4px}}
</style></head><body><div class="card">
<h1>用 Ballast 手机 App 扫这个码</h1>
<p>App 里：更多 → 连接电脑（高级模式）→ 扫码配对。10 分钟内有效，用一次就作废。</p>
{svg}
<div class="code">{code['code']}</div>
<p>扫不了码时手动填：电脑地址 <code>{PUBLIC_URL}</code>，配对码见上。</p>
<p>有效期到 {code['expires_at'][11:16]}（北京时间）。</p>
</div></body></html>""", encoding="utf-8")
    webbrowser.open(page.as_uri())
    print(f"配对码 {code['code']}，页面 {page}")


if __name__ == "__main__":
    main()
