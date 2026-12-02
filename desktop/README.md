# Ballast 原生 Windows WebView2 桌面壳

为本地投资系统 **Ballast（压舱石）** 打造的原生 Windows 桌面客户端（.NET 8 WinForms + Microsoft Edge WebView2），双击 `Ballast.exe` 即开即用，无需打开终端或手动输网址。

## 核心特性

1. **单实例与窗口唤醒**：命名 `Mutex` + 本地命名管道 IPC；重复双击 `Ballast.exe` 自动唤起并恢复已有窗口到前台。
2. **原生无闪烁启动页与后台自启**：
   - 启动即显示暖象牙纸底（`#F6F2EA`）、深墨绿（`#0E6E50`）、暗金（`#B68228`）品牌启动页；
   - 并行初始化 WebView2 并探测 `http://127.0.0.1:8870/api/health`（严格校验 `status=="ok"` 且 `app=="ballast"`）；
   - 8870 已就绪时直接复用、瞬间进入工作台；未运行时自动按 `BALLAST_HOME` → 同级/上级目录 → `N:\投资系统\系统` 定位目录，以 `pythonw.exe -X utf8 -B run_workbench.py` 隐身无黑框拉起服务（日志写入 `数据\runlog\工作台_desktop.log`），最多轮询 20 秒，失败则展示简体中文排障页与「重试连接」按钮。
3. **系统托盘与原生交互**：
   - 用户数据目录隔离在 `%LOCALAPPDATA%\Ballast\WebView2`，窗口尺寸/位置/最大化/缩放比例保存在 `%LOCALAPPDATA%\Ballast\window.json`；
   - 点击右上角「×」默认最小化到系统托盘（首次弹出提示），右键托盘支持：打开主窗口、快捷直达（总览 / 持仓体检 / 导入持仓 / 实盘调仓 / 规则回测）、浏览器打开、重启本机后台服务、彻底退出 Ballast；
   - 退出时仅关闭桌面壳亲手拉起的后端进程，绝不误杀由计划任务 `InvestWorkbench` 守护的常驻服务；
   - 支持 `<input type="file">` 文件上传（CSV/Excel/持仓截图）与原生下载导出提示条（自动保存至下载目录，一键打开文件或所在文件夹）；
   - 支持快捷键：`F5` / `Ctrl+R` 刷新、`Ctrl+Shift+R` 强刷、`Alt+Left/Right` 前进后退、`Ctrl+= / - / 0` 缩放、`F11` 全屏切换。
4. **命令行无头自检模式**：
   - `Ballast.exe --probe`：不弹窗口，检测 WebView2 运行时、Ballast 根目录、Python 环境与 8870 健康检查，打印 JSON 并以退出码 `0`（正常）或 `1`（异常）结束。
   - `Ballast.exe --exit`：向正在运行的桌面端实例发送优雅退出指令。
   - `Ballast.exe --navigate /checkup`：启动或唤醒窗口并直达指定页面。

## 构建与发布

```powershell
# 默认发布为自包含单文件（双击即开，零 .NET 依赖报错）
powershell -ExecutionPolicy Bypass -File N:\投资系统\系统\desktop\build_desktop.ps1

# 如需重新生成多分辨率品牌图标后再发布
powershell -ExecutionPolicy Bypass -File N:\投资系统\系统\desktop\build_desktop.ps1 -RegenerateIcon
```

发布产物位于 `N:\投资系统\发布\Ballast桌面版\Ballast.exe`。

## 目录结构

```text
desktop/
├── assets/
│   ├── generate_icon.py   # 生成多分辨率 .ico / .png / .svg 品牌图标
│   ├── ballast.svg        # 矢量源文件
│   ├── ballast_256.png    # 256x256 启动页徽章
│   └── ballast.ico        # 16~256px 多分辨率 Windows 图标
├── Ballast.Desktop.csproj # .NET 8 WinForms + WebView2 工程
├── Program.cs             # 入口、--probe 自检、单实例调度
├── MainForm.cs            # 主窗体、WebView2、快捷键、下载条、托盘菜单
├── BackendManager.cs      # 8870 健康探测、隐身拉起、重启与安全退出
├── SingleInstanceManager.cs # Mutex + 命名管道窗口唤醒
├── SplashAndErrorPanel.cs # 无闪烁原生启动页与简体中文排障页
├── TrayMenuRenderer.cs    # 暖象牙/深墨绿系统托盘菜单渲染器
├── WindowStateStore.cs    # 窗口几何与偏好持久化
├── NativeMethods.cs       # Win32 窗口唤醒、标题栏配色与端口 PID 查询
├── build_desktop.ps1      # 一键编译发布脚本
└── README.md
```
