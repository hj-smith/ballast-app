"""插件式页面（掌门 11-19 定）：一个功能一个模块 `pages/<名>.py`，模板 `templates/<名>.html`。

每个模块定义：
- `router = APIRouter()`：本页的全部路由（GET 页面、POST 动作、JSON 接口）。
- `NAV = [dict(group="行情", title="个股", path="/stock", section="stock", order=10, icon="<path d='…'/>")]`：
  左侧导航条目，可以没有。group 取 kit.NAV_GROUPS 里的名字；section 和模板名一致时该项高亮。

server.py 末尾按文件名顺序自动 include 所有模块，导航自动出现；新增页面不用改 server.py 和 base.html。
公共工具（渲染、缓存、按代码找证券、日线）从 `invest.app.kit` 取。
"""
