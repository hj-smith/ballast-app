# Ballast 原生 Windows WebView2 桌面壳

为本地投资系统 **Ballast（压舱石）** 打造的原生 Windows 桌面客户端（.NET 8 WinForms + Microsoft Edge WebView2），双击 `Ballast.exe` 即开即用，无需打开终端或手动输网址。

## 核心特性

1. **单实例与窗口唤醒**：命名 `Mutex` + 本地命名管道 IPC；重复双击 `Ballast.exe` 自动唤起并恢复已有窗口到前台。
2. **自动连接工作台**：
   - 按 `BALLAST_HOME` → 同级或上级目录 → `N:\投资系统\系统` 查找 `run_workbench.py`。找到后使用本机模式，探测 `http://127.0.0.1:8870/api/health`，并校验 `status` 为 `ok`、`app` 为 `ballast`。服务尚未启动时，由桌面端在后台启动，日志写入 `数据\runlog\工作台_desktop.log`。
   - 未找到本机后端时使用远程模式，直接连接外网入口。首次打开时在分享平台登录，可勾选「30 天记住设备」。外网入口连不上时，窗口会提示检查网络和台式机，并提供「重试连接」。
3. **系统托盘与原生交互**：
   - WebView2 将远程登录状态保存在 `%LOCALAPPDATA%\Ballast\WebView2`。窗口尺寸、位置、最大化状态和缩放比例保存在 `%LOCALAPPDATA%\Ballast\window.json`。
   - 点击右上角「×」可最小化到托盘。托盘菜单支持打开主窗口、快捷直达、在浏览器中打开当前入口和退出。使用本机模式时，还可重启本机后台服务。
   - 退出时仅关闭桌面壳亲手拉起的后端进程，绝不误杀由计划任务 `InvestWorkbench` 守护的常驻服务；
   - 支持 `<input type="file">` 文件上传（CSV/Excel/持仓截图）与原生下载导出提示条（自动保存至下载目录，一键打开文件或所在文件夹）；
   - 支持快捷键：`F5` / `Ctrl+R` 刷新、`Ctrl+Shift+R` 强刷、`Alt+Left/Right` 前进后退、`Ctrl+= / - / 0` 缩放、`F11` 全屏切换。
4. **命令行无头自检模式**：
   - `Ballast.exe --probe`：打印 JSON，包含 `mode`（`local` 或 `remote`）、`service_url` 和 WebView2 状态。本机模式还检查 Python 环境及 8870 服务健康状态。远程模式显示 `health: not_checked`，外网连通性由桌面窗口实际加载时验证。
   - `Ballast.exe --force-remote --probe`：即使当前电脑有本机后端，也按远程模式自检。去掉 `--probe` 可在退出已有实例后启动远程窗口。
   - `Ballast.exe --exit`：向正在运行的桌面端实例发送优雅退出指令。
   - `Ballast.exe --navigate /checkup`：启动或唤醒窗口并直达指定页面。

## 修改外网入口

默认地址在构建时从本机的 `desktop\remote_url.local.txt`（一行地址，不进仓库）写进程序。需要换地址时，在 `Ballast.exe` 同目录新建 `Ballast.json`，填入完整入口地址并重新启动桌面端。

```json
{"remote_url": "https://<分享平台域名>/invest/"}
```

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
