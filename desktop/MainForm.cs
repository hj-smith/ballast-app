using System.Diagnostics;
using System.Reflection;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

namespace Ballast.Desktop;

internal sealed class MainForm : Form
{
    private const string WindowTitle = "Ballast · 压舱石";

    private readonly BackendManager? _backend;
    private readonly Uri _serviceUrl;
    private readonly WindowStateData _windowState;
    private readonly string _initialPath;
    private readonly Icon _appIcon;

    private readonly WebView2 _webView;
    private readonly SplashAndErrorPanel _splash;
    private readonly Panel _downloadBar;
    private readonly Label _downloadLabel;
    private readonly Button _downloadOpenFileBtn;
    private readonly Button _downloadOpenFolderBtn;
    private readonly Button _downloadCloseBtn;
    private readonly System.Windows.Forms.Timer _downloadHideTimer;
    private readonly System.Windows.Forms.Timer _saveStateTimer;

    private readonly NotifyIcon _trayIcon;
    private readonly ContextMenuStrip _trayMenu;

    private CancellationTokenSource? _bootCts;
    private bool _webViewReady;
    private bool _firstNavigationShown;
    private bool _forceExit;
    private bool _isFullscreen;
    private FormBorderStyle _preFullscreenBorderStyle;
    private FormWindowState _preFullscreenWindowState;
    private Rectangle _preFullscreenBounds;
    private string? _lastDownloadedPath;
    private string _pendingPath;

    public MainForm(BackendManager? backend, Uri serviceUrl, string initialPath)
    {
        _backend = backend;
        _serviceUrl = serviceUrl;
        _initialPath = NormalizePath(initialPath);
        _pendingPath = _initialPath;
        _windowState = WindowStateStore.Load();
        _appIcon = LoadAppIcon();

        Text = WindowTitle;
        Icon = _appIcon;
        BackColor = SplashAndErrorPanel.WarmIvory;
        MinimumSize = new Size(900, 620);
        KeyPreview = true;
        WindowStateStore.ApplyToForm(this, _windowState);

        // 1. WebView2 宿主控件（背景与暖象牙一致，消除白屏闪烁）
        _webView = new WebView2
        {
            Dock = DockStyle.Fill,
            DefaultBackgroundColor = SplashAndErrorPanel.WarmIvory,
            Visible = true,
        };

        // 2. 底部轻量下载提示条（导出 CSV/HTML 研报时顺滑提示，默认隐藏）
        _downloadBar = new Panel
        {
            Dock = DockStyle.Bottom,
            Height = 42,
            Visible = false,
            BackColor = SplashAndErrorPanel.PaperCard,
            Padding = new Padding(14, 6, 10, 6),
        };
        _downloadBar.Paint += (_, e) =>
        {
            using var pen = new Pen(SplashAndErrorPanel.BorderHairline, 1);
            e.Graphics.DrawLine(pen, 0, 0, _downloadBar.Width, 0);
        };

        _downloadLabel = new Label
        {
            Dock = DockStyle.Fill,
            TextAlign = ContentAlignment.MiddleLeft,
            Font = new Font("Microsoft YaHei UI", 9.2f, FontStyle.Regular),
            ForeColor = SplashAndErrorPanel.InkPrimary,
            AutoEllipsis = true,
        };

        _downloadOpenFileBtn = CreateMiniBarButton("打开文件", primary: true);
        _downloadOpenFileBtn.Width = 82;
        _downloadOpenFileBtn.Click += (_, _) => OpenDownloadedFile();

        _downloadOpenFolderBtn = CreateMiniBarButton("打开目录", primary: false);
        _downloadOpenFolderBtn.Width = 82;
        _downloadOpenFolderBtn.Click += (_, _) => OpenDownloadedFolder();

        _downloadCloseBtn = CreateMiniBarButton("×", primary: false);
        _downloadCloseBtn.Width = 30;
        _downloadCloseBtn.Click += (_, _) => _downloadBar.Visible = false;

        var downloadActions = new FlowLayoutPanel
        {
            Dock = DockStyle.Right,
            AutoSize = true,
            WrapContents = false,
            FlowDirection = FlowDirection.LeftToRight,
            Padding = new Padding(0, 1, 0, 0),
            BackColor = Color.Transparent,
        };
        downloadActions.Controls.AddRange(new Control[]
        {
            _downloadOpenFileBtn, _downloadOpenFolderBtn, _downloadCloseBtn
        });
        _downloadBar.Controls.Add(_downloadLabel);
        _downloadBar.Controls.Add(downloadActions);

        _downloadHideTimer = new System.Windows.Forms.Timer { Interval = 12000 };
        _downloadHideTimer.Tick += (_, _) =>
        {
            _downloadHideTimer.Stop();
            _downloadBar.Visible = false;
        };

        // 3. 原生启动页与排障页（覆盖在最上层，页面就绪后无缝隐去）
        _splash = new SplashAndErrorPanel(isRemote: _backend is null);
        _splash.RetryClicked += (_, _) => _ = BootstrapAsync(_pendingPath);
        _splash.OpenLogClicked += (_, _) => OpenLogFile();
        _splash.OpenBrowserClicked += (_, _) => OpenInSystemBrowser(_serviceUrl.AbsoluteUri);

        Controls.Add(_webView);
        Controls.Add(_downloadBar);
        Controls.Add(_splash);
        _splash.BringToFront();

        // 4. 窗口几何防抖保存定时器
        _saveStateTimer = new System.Windows.Forms.Timer { Interval = 450 };
        _saveStateTimer.Tick += (_, _) =>
        {
            _saveStateTimer.Stop();
            PersistWindowState();
        };

        Move += (_, _) => ScheduleSaveState();
        Resize += (_, _) => ScheduleSaveState();

        // 5. 系统托盘菜单与图标（主窗口显示后再激活托盘，确保主窗口句柄优先注册）
        _trayMenu = BuildTrayMenu();
        _trayIcon = new NotifyIcon
        {
            Icon = _appIcon,
            Text = "Ballast · 投资工作台",
            ContextMenuStrip = _trayMenu,
            Visible = false,
        };
        _trayIcon.DoubleClick += (_, _) => RestoreAndFocus();
        _trayIcon.MouseClick += (_, e) =>
        {
            if (e.Button == MouseButtons.Left)
                RestoreAndFocus();
        };

        HandleCreated += (_, _) => NativeMethods.ApplyWarmTitleBar(Handle);
        Shown += (_, _) =>
        {
            _trayIcon.Visible = true;
            _ = BootstrapAsync(_initialPath);
        };
        FormClosing += OnFormClosing;
    }

    private static Button CreateMiniBarButton(string text, bool primary)
    {
        var btn = new Button
        {
            Text = text,
            Height = 28,
            Margin = new Padding(6, 0, 0, 0),
            FlatStyle = FlatStyle.Flat,
            Font = new Font("Microsoft YaHei UI", 8.8f, primary ? FontStyle.Bold : FontStyle.Regular),
            BackColor = primary ? SplashAndErrorPanel.DeepEmerald : SplashAndErrorPanel.WarmIvory,
            ForeColor = primary ? Color.White : SplashAndErrorPanel.InkPrimary,
            Cursor = Cursors.Hand,
        };
        btn.FlatAppearance.BorderSize = primary ? 0 : 1;
        btn.FlatAppearance.BorderColor = SplashAndErrorPanel.BorderHairline;
        return btn;
    }

    private ContextMenuStrip BuildTrayMenu()
    {
        var menu = new ContextMenuStrip
        {
            Renderer = new TrayMenuRenderer(),
            Font = new Font("Microsoft YaHei UI", 9.5f, FontStyle.Regular),
            ShowImageMargin = false,
            Padding = new Padding(3, 5, 3, 5),
        };

        var openMain = new ToolStripMenuItem("打开 Ballast 主窗口")
        {
            Font = new Font("Microsoft YaHei UI", 9.5f, FontStyle.Bold),
            ForeColor = SplashAndErrorPanel.DeepEmerald,
        };
        openMain.Click += (_, _) => RestoreAndFocus();
        menu.Items.Add(openMain);

        menu.Items.Add(new ToolStripSeparator());

        var quickHeader = new ToolStripMenuItem("快捷直达")
        {
            Enabled = false,
            Font = new Font("Microsoft YaHei UI", 8.5f, FontStyle.Regular),
        };
        menu.Items.Add(quickHeader);

        (string label, string path)[] shortcuts =
        {
            ("总览", "/"),
            ("持仓体检", "/checkup"),
            ("导入持仓", "/import"),
            ("实盘调仓", "/rebalance"),
            ("规则回测", "/backtest"),
        };

        foreach (var (label, path) in shortcuts)
        {
            var item = new ToolStripMenuItem($"  {label}");
            item.Click += (_, _) => NavigateAndFocus(path);
            menu.Items.Add(item);
        }

        menu.Items.Add(new ToolStripSeparator());

        var openBrowser = new ToolStripMenuItem("在浏览器中打开");
        openBrowser.Click += (_, _) => OpenInSystemBrowser(_serviceUrl.AbsoluteUri);
        menu.Items.Add(openBrowser);

        if (_backend is { } backend)
        {
            var restartSvc = new ToolStripMenuItem("重启本机后台服务");
            restartSvc.Click += (_, _) => _ = RestartServiceAsync(backend);
            menu.Items.Add(restartSvc);
        }

        menu.Items.Add(new ToolStripSeparator());

        var exitItem = new ToolStripMenuItem("退出 Ballast")
        {
            ForeColor = Color.FromArgb(168, 52, 38),
        };
        exitItem.Click += (_, _) => GracefulExit();
        menu.Items.Add(exitItem);

        return menu;
    }

    private async Task BootstrapAsync(string targetPath)
    {
        _pendingPath = NormalizePath(targetPath);
        _bootCts?.Cancel();
        _bootCts?.Dispose();
        _bootCts = new CancellationTokenSource();
        var ct = _bootCts.Token;

        _splash.ShowLoading(_backend is null ? "正在连接 Ballast 外网入口…" : "正在连接本机 Ballast 服务…");

        try
        {
            var webViewTask = EnsureWebView2InitializedAsync();
            if (_backend is { } backend)
            {
                // 本机模式并行初始化 WebView2 与探测后端
                var backendTask = backend.EnsureBackendReadyAsync(
                    status => SafeUi(() => _splash.UpdateStatus(status)),
                    ct);

                await Task.WhenAll(webViewTask, backendTask);
                var backendRes = await backendTask;
                ct.ThrowIfCancellationRequested();

                if (!backendRes.Ready)
                {
                    _splash.ShowError(
                        "无法启动或连接 Ballast 本机服务",
                        backendRes.ErrorMessage ?? "请检查本地工作台服务状态。",
                        BuildDiagnostics(backendRes.LogTail));
                    return;
                }
            }

            await webViewTask;
            ct.ThrowIfCancellationRequested();
            _splash.UpdateStatus("正在载入工作台…");
            NavigateToPath(_pendingPath);
        }
        catch (OperationCanceledException)
        {
            // 已被新的引导请求替代或窗口正在退出
        }
        catch (WebView2RuntimeNotFoundException ex)
        {
            _splash.ShowError(
                "未检测到 Microsoft Edge WebView2 运行时",
                "Ballast 桌面端依赖系统自带的 WebView2 组件渲染界面，请安装 Evergreen WebView2 Runtime 后重试，或先点击「浏览器打开」。",
                ex.Message);
        }
        catch (Exception ex)
        {
            _splash.ShowError(
                "Ballast 桌面端初始化遇到异常",
                ex.Message,
                BuildDiagnostics(_backend?.ReadLogTail(16)));
        }
    }

    private async Task EnsureWebView2InitializedAsync()
    {
        if (_webViewReady && _webView.CoreWebView2 is not null)
            return;

        Directory.CreateDirectory(WindowStateStore.WebView2UserDataDir);
        var env = await CoreWebView2Environment.CreateAsync(
            browserExecutableFolder: null,
            userDataFolder: WindowStateStore.WebView2UserDataDir);

        await _webView.EnsureCoreWebView2Async(env);

        var core = _webView.CoreWebView2
                   ?? throw new InvalidOperationException("WebView2 CoreWebView2 初始化后为空。");
        core.Settings.AreDefaultContextMenusEnabled = true;
        core.Settings.AreBrowserAcceleratorKeysEnabled = true;
        core.Settings.AreDevToolsEnabled = true;
        core.Settings.IsStatusBarEnabled = false;
        core.Settings.IsZoomControlEnabled = true;

        _webView.ZoomFactor = _windowState.ZoomFactor;

        core.DOMContentLoaded += (_, _) =>
        {
            if (!_firstNavigationShown)
            {
                _firstNavigationShown = true;
                _splash.HideSplash();
            }
        };

        core.NavigationCompleted += (_, e) =>
        {
            if (_backend is null && (e.HttpStatusCode >= 500 ||
                (!e.IsSuccess && e.HttpStatusCode == 0 && e.WebErrorStatus != CoreWebView2WebErrorStatus.OperationCanceled)))
            {
                string status = e.HttpStatusCode > 0 ? $"HTTP {e.HttpStatusCode}" : e.WebErrorStatus.ToString();
                _splash.ShowError(
                    "连不上台式机上的 Ballast（外网入口）",
                    "请检查网络是否正常、台式机是否开机，然后点击「重试连接」。",
                    $"外网入口：{_serviceUrl.AbsoluteUri}{Environment.NewLine}连接状态：{status}");
                return;
            }

            if (e.IsSuccess)
            {
                _firstNavigationShown = true;
                _splash.HideSplash();
                return;
            }

            // 忽略用户主动中断或重定向引起的取消错误
            if (e.WebErrorStatus == CoreWebView2WebErrorStatus.OperationCanceled)
                return;

            // 本机主页面连接中断时，允许重试并恢复后台服务
            if (_backend is { } backend && e.WebErrorStatus is (CoreWebView2WebErrorStatus.ConnectionAborted
                or CoreWebView2WebErrorStatus.CannotConnect
                or CoreWebView2WebErrorStatus.Disconnected
                or CoreWebView2WebErrorStatus.Timeout))
            {
                _splash.ShowError(
                    "本机工作台连接中断",
                    $"无法访问 127.0.0.1:8870（状态：{e.WebErrorStatus}）。点击「重试连接」将自动检测并恢复后台服务。",
                    BuildDiagnostics(backend.ReadLogTail(20)));
            }
        };

        core.DocumentTitleChanged += (_, _) =>
        {
            var title = core.DocumentTitle?.Trim();
            Text = string.IsNullOrEmpty(title) || string.Equals(title, "Ballast", StringComparison.OrdinalIgnoreCase)
                ? WindowTitle
                : $"{title} — Ballast";
        };

        core.NewWindowRequested += OnNewWindowRequested;
        core.DownloadStarting += OnDownloadStarting;
        core.ProcessFailed += OnWebViewProcessFailed;

        _webView.ZoomFactorChanged += (_, _) =>
        {
            _windowState.ZoomFactor = Math.Clamp(_webView.ZoomFactor, 0.5, 2.0);
            ScheduleSaveState();
        };

        // WinForms WebView2 控件会把浏览器加速键桥接到 KeyDown / ProcessCmdKey
        _webView.KeyDown += OnWebViewKeyDown;

        _webViewReady = true;
    }

    private void OnNewWindowRequested(object? sender, CoreWebView2NewWindowRequestedEventArgs e)
    {
        if (Uri.TryCreate(e.Uri, UriKind.Absolute, out var uri))
        {
            bool isLocalBallast =
                (uri.Host.Equals("127.0.0.1", StringComparison.OrdinalIgnoreCase)
                 || uri.Host.Equals("localhost", StringComparison.OrdinalIgnoreCase))
                && uri.Port == BackendManager.ServicePort;

            bool useCurrentWindow = _backend is null
                ? uri.GetLeftPart(UriPartial.Authority) == _serviceUrl.GetLeftPart(UriPartial.Authority)
                  || (uri.Scheme == "blob" && uri.AbsolutePath.StartsWith(_serviceUrl.GetLeftPart(UriPartial.Authority) + "/", StringComparison.Ordinal))
                : isLocalBallast && !uri.AbsolutePath.StartsWith("/api/", StringComparison.OrdinalIgnoreCase);

            if (useCurrentWindow)
            {
                e.Handled = true;
                _webView.CoreWebView2?.Navigate(e.Uri);
                return;
            }

            // 外部链接交由系统默认浏览器打开，保留当前工作页
            e.Handled = true;
            OpenInSystemBrowser(e.Uri);
        }
    }

    private void OnDownloadStarting(object? sender, CoreWebView2DownloadStartingEventArgs e)
    {
        var op = e.DownloadOperation;
        var downloadsDir = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
            "Downloads");
        Directory.CreateDirectory(downloadsDir);

        var suggestedName = Path.GetFileName(e.ResultFilePath);
        if (string.IsNullOrWhiteSpace(suggestedName))
            suggestedName = $"ballast_export_{DateTime.Now:yyyyMMdd_HHmmss}";

        var targetPath = GetUniqueFilePath(downloadsDir, suggestedName);
        e.ResultFilePath = targetPath;
        e.Handled = true;

        _lastDownloadedPath = targetPath;
        _downloadHideTimer.Stop();
        _downloadLabel.Text = $"正在导出：{Path.GetFileName(targetPath)}…";
        _downloadOpenFileBtn.Enabled = false;
        _downloadBar.Visible = true;

        op.StateChanged += (_, _) =>
        {
            SafeUi(() =>
            {
                if (op.State == CoreWebView2DownloadState.Completed)
                {
                    _lastDownloadedPath = op.ResultFilePath;
                    _downloadLabel.Text = $"已保存到下载目录：{Path.GetFileName(op.ResultFilePath)}";
                    _downloadOpenFileBtn.Enabled = true;
                    _downloadBar.Visible = true;
                    _downloadHideTimer.Stop();
                    _downloadHideTimer.Start();
                }
                else if (op.State == CoreWebView2DownloadState.Interrupted)
                {
                    _downloadLabel.Text = $"导出未完成（{op.InterruptReason}）：{Path.GetFileName(op.ResultFilePath)}";
                    _downloadOpenFileBtn.Enabled = false;
                    _downloadBar.Visible = true;
                }
            });
        };
    }

    private void OnWebViewProcessFailed(object? sender, CoreWebView2ProcessFailedEventArgs e)
    {
        if (e.ProcessFailedKind == CoreWebView2ProcessFailedKind.BrowserProcessExited)
        {
            _webViewReady = false;
            _firstNavigationShown = false;
            _splash.ShowError(
                "WebView2 渲染进程意外退出",
                "点击「重试连接」可重新加载 Ballast 界面。",
                $"ProcessFailedKind: {e.ProcessFailedKind}");
        }
        else
        {
            _webView.CoreWebView2?.Reload();
        }
    }

    private void OnWebViewKeyDown(object? sender, KeyEventArgs e)
    {
        if (TryHandleShortcut(e.KeyCode, e.Modifiers))
        {
            e.Handled = true;
            e.SuppressKeyPress = true;
        }
    }

    protected override bool ProcessCmdKey(ref Message msg, Keys keyData)
    {
        var key = keyData & Keys.KeyCode;
        var mods = keyData & Keys.Modifiers;
        if (TryHandleShortcut(key, mods))
            return true;

        return base.ProcessCmdKey(ref msg, keyData);
    }

    private bool TryHandleShortcut(Keys key, Keys mods)
    {
        // F11 全屏切换
        if (key == Keys.F11 && mods == Keys.None)
        {
            ToggleFullscreen();
            return true;
        }

        // F5 / Ctrl+R 刷新
        if ((key == Keys.F5 && mods == Keys.None) || (key == Keys.R && mods == Keys.Control))
        {
            if (_webViewReady && _webView.CoreWebView2 is not null && !_splash.Visible)
                _webView.CoreWebView2.Reload();
            else
                _ = BootstrapAsync(_pendingPath);
            return true;
        }

        // Ctrl+Shift+R 强制刷新
        if (key == Keys.R && mods == (Keys.Control | Keys.Shift))
        {
            if (_webViewReady && _webView.CoreWebView2 is not null)
                _ = _webView.CoreWebView2.ExecuteScriptAsync("location.reload(true)");
            return true;
        }

        // Alt+Left / Alt+Right 前进后退
        if (key == Keys.Left && mods == Keys.Alt)
        {
            if (_webViewReady && _webView.CoreWebView2 is { CanGoBack: true })
                _webView.CoreWebView2.GoBack();
            return true;
        }

        if (key == Keys.Right && mods == Keys.Alt)
        {
            if (_webViewReady && _webView.CoreWebView2 is { CanGoForward: true })
                _webView.CoreWebView2.GoForward();
            return true;
        }

        // Ctrl+= / Ctrl+- / Ctrl+0 缩放
        if (mods == Keys.Control)
        {
            if (key is Keys.Oemplus or Keys.Add)
            {
                AdjustZoom(+0.1);
                return true;
            }
            if (key is Keys.OemMinus or Keys.Subtract)
            {
                AdjustZoom(-0.1);
                return true;
            }
            if (key is Keys.D0 or Keys.NumPad0)
            {
                SetZoom(1.0);
                return true;
            }
        }

        return false;
    }

    private void AdjustZoom(double delta)
    {
        if (!_webViewReady) return;
        double next = Math.Round(Math.Clamp(_webView.ZoomFactor + delta, 0.5, 2.0), 2);
        SetZoom(next);
    }

    private void SetZoom(double zoom)
    {
        if (!_webViewReady) return;
        _webView.ZoomFactor = zoom;
        _windowState.ZoomFactor = zoom;
        ScheduleSaveState();
    }

    private void ToggleFullscreen()
    {
        if (!_isFullscreen)
        {
            _preFullscreenBorderStyle = FormBorderStyle;
            _preFullscreenWindowState = WindowState;
            _preFullscreenBounds = Bounds;

            FormBorderStyle = FormBorderStyle.None;
            WindowState = FormWindowState.Normal;
            Bounds = Screen.FromControl(this).Bounds;
            _isFullscreen = true;
        }
        else
        {
            FormBorderStyle = _preFullscreenBorderStyle;
            Bounds = _preFullscreenBounds;
            WindowState = _preFullscreenWindowState;
            _isFullscreen = false;
        }
    }

    private async Task RestartServiceAsync(BackendManager backend)
    {
        RestoreAndFocus();
        _bootCts?.Cancel();
        _bootCts?.Dispose();
        _bootCts = new CancellationTokenSource();
        var ct = _bootCts.Token;

        string currentPath = "/";
        try
        {
            if (_webViewReady && _webView.Source is { } src && src.Port == BackendManager.ServicePort)
                currentPath = src.PathAndQuery;
        }
        catch { }

        _firstNavigationShown = false;
        _splash.ShowLoading("正在重启 Ballast 本机后台服务…");

        try
        {
            var res = await backend.RestartBackendAsync(
                status => SafeUi(() => _splash.UpdateStatus(status)),
                ct);

            if (!res.Ready)
            {
                _splash.ShowError(
                    "重启本机后台服务失败",
                    res.ErrorMessage ?? "未能重新连接到 127.0.0.1:8870。",
                    BuildDiagnostics(res.LogTail));
                return;
            }

            _splash.UpdateStatus("服务已重启，正在刷新界面…");
            NavigateToPath(currentPath);
        }
        catch (OperationCanceledException) { }
        catch (Exception ex)
        {
            _splash.ShowError("重启本机后台服务异常", ex.Message, BuildDiagnostics(backend.ReadLogTail(20)));
        }
    }

    public void HandleIpcCommand(string command)
    {
        SafeUi(() =>
        {
            if (string.Equals(command, "EXIT", StringComparison.OrdinalIgnoreCase))
            {
                GracefulExit();
                return;
            }

            if (command.StartsWith("NAV:", StringComparison.OrdinalIgnoreCase))
            {
                var path = command.Substring(4).Trim();
                NavigateAndFocus(path);
                return;
            }

            RestoreAndFocus();
        });
    }

    public void NavigateAndFocus(string path)
    {
        RestoreAndFocus();
        _pendingPath = NormalizePath(path);
        if (_webViewReady && _webView.CoreWebView2 is not null && !_splash.Visible)
        {
            NavigateToPath(_pendingPath);
        }
        else
        {
            _ = BootstrapAsync(_pendingPath);
        }
    }

    private void NavigateToPath(string path)
    {
        var url = path == "/"
            ? _serviceUrl.AbsoluteUri
            : _serviceUrl.GetLeftPart(UriPartial.Path).TrimEnd('/') + path;
        _webView.CoreWebView2?.Navigate(url);
    }

    public void RestoreAndFocus()
    {
        if (!Visible) Show();
        if (WindowState == FormWindowState.Minimized)
            WindowState = _windowState.IsMaximized ? FormWindowState.Maximized : FormWindowState.Normal;

        // 结合 TopMost 微切，可靠突破 Windows 前台焦点限制
        bool prevTopMost = TopMost;
        TopMost = true;
        BringToFront();
        Activate();
        TopMost = prevTopMost;
        NativeMethods.SetForegroundWindow(Handle);
    }

    private void OnFormClosing(object? sender, FormClosingEventArgs e)
    {
        PersistWindowState();

        if (!_forceExit && e.CloseReason == CloseReason.UserClosing)
        {
            e.Cancel = true;
            Hide();

            if (!_windowState.HasShownMinimizeTip)
            {
                _windowState.HasShownMinimizeTip = true;
                WindowStateStore.Save(_windowState);
                _trayIcon.ShowBalloonTip(
                    4500,
                    "Ballast 压舱石",
                    "Ballast 已最小化到托盘，右键可完全退出",
                    ToolTipIcon.Info);
            }
            return;
        }

        CleanupBeforeExit();
    }

    public void GracefulExit()
    {
        _forceExit = true;
        PersistWindowState();
        CleanupBeforeExit();
        Close();
        Application.Exit();
    }

    private bool _cleanedUp;

    private void CleanupBeforeExit()
    {
        if (_cleanedUp) return;
        _cleanedUp = true;

        try { _bootCts?.Cancel(); } catch { }
        try { _saveStateTimer.Stop(); } catch { }
        try { _downloadHideTimer.Stop(); } catch { }
        try
        {
            _trayIcon.Visible = false;
            _trayIcon.Dispose();
        }
        catch { }

        // 仅优雅关闭由本桌面壳拉起的后端，外部计划任务服务保持常驻不误杀
        _backend?.StopOwnedBackendIfAny();
    }

    private void ScheduleSaveState()
    {
        if (_isFullscreen || WindowState == FormWindowState.Minimized) return;
        _saveStateTimer.Stop();
        _saveStateTimer.Start();
    }

    private void PersistWindowState()
    {
        if (_isFullscreen) return;

        if (WindowState == FormWindowState.Normal)
        {
            _windowState.X = Location.X;
            _windowState.Y = Location.Y;
            _windowState.Width = Size.Width;
            _windowState.Height = Size.Height;
            _windowState.IsMaximized = false;
        }
        else if (WindowState == FormWindowState.Maximized)
        {
            _windowState.X = RestoreBounds.X;
            _windowState.Y = RestoreBounds.Y;
            _windowState.Width = RestoreBounds.Width;
            _windowState.Height = RestoreBounds.Height;
            _windowState.IsMaximized = true;
        }

        WindowStateStore.Save(_windowState);
    }

    private void OpenDownloadedFile()
    {
        if (string.IsNullOrEmpty(_lastDownloadedPath) || !File.Exists(_lastDownloadedPath)) return;
        try
        {
            Process.Start(new ProcessStartInfo(_lastDownloadedPath) { UseShellExecute = true });
        }
        catch { }
    }

    private void OpenDownloadedFolder()
    {
        if (string.IsNullOrEmpty(_lastDownloadedPath)) return;
        try
        {
            if (File.Exists(_lastDownloadedPath))
                Process.Start("explorer.exe", $"/select,\"{_lastDownloadedPath}\"");
            else
                Process.Start("explorer.exe", Path.GetDirectoryName(_lastDownloadedPath) ?? string.Empty);
        }
        catch { }
    }

    private void OpenLogFile()
    {
        if (_backend is not { } backend) return;

        try
        {
            if (File.Exists(backend.LogFilePath))
            {
                Process.Start(new ProcessStartInfo(backend.LogFilePath) { UseShellExecute = true });
                return;
            }
            var dir = Path.GetDirectoryName(backend.LogFilePath);
            if (!string.IsNullOrEmpty(dir) && Directory.Exists(dir))
            {
                Process.Start("explorer.exe", dir);
            }
        }
        catch { }
    }

    private static void OpenInSystemBrowser(string url)
    {
        try
        {
            Process.Start(new ProcessStartInfo(url) { UseShellExecute = true });
        }
        catch { }
    }

    private string BuildDiagnostics(string? logTail)
    {
        if (_backend is null) return $"外网入口：{_serviceUrl.AbsoluteUri}";

        var lines = new List<string>
        {
            $"Ballast 根目录：{_backend.BallastHome}",
            $"Python 环境：{_backend.PythonwPath}",
            $"服务地址：{_serviceUrl.AbsoluteUri}",
            $"启动日志：{_backend.LogFilePath}",
        };
        if (!string.IsNullOrWhiteSpace(logTail))
        {
            lines.Add(string.Empty);
            lines.Add("—— 最近日志 ——");
            lines.Add(logTail);
        }
        return string.Join(Environment.NewLine, lines);
    }

    private static string NormalizePath(string? path)
    {
        if (string.IsNullOrWhiteSpace(path)) return "/";
        return path.StartsWith('/') ? path : "/" + path;
    }

    private static string GetUniqueFilePath(string dir, string fileName)
    {
        var candidate = Path.Combine(dir, fileName);
        if (!File.Exists(candidate)) return candidate;

        var stem = Path.GetFileNameWithoutExtension(fileName);
        var ext = Path.GetExtension(fileName);
        for (int i = 1; i <= 999; i++)
        {
            var next = Path.Combine(dir, $"{stem} ({i}){ext}");
            if (!File.Exists(next)) return next;
        }
        return Path.Combine(dir, $"{stem}_{DateTime.Now:yyyyMMddHHmmss}{ext}");
    }

    private void SafeUi(Action action)
    {
        if (IsDisposed) return;
        if (InvokeRequired)
        {
            try { BeginInvoke(action); } catch { }
        }
        else
        {
            action();
        }
    }

    private static Icon LoadAppIcon()
    {
        try
        {
            var asm = Assembly.GetExecutingAssembly();
            using var stream = asm.GetManifestResourceStream("Ballast.Desktop.assets.ballast.ico");
            if (stream is not null)
                return new Icon(stream);
        }
        catch { }
        return SystemIcons.Application;
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            CleanupBeforeExit();
            _bootCts?.Dispose();
            _saveStateTimer.Dispose();
            _downloadHideTimer.Dispose();
            _trayMenu.Dispose();
            _appIcon.Dispose();
        }
        base.Dispose(disposing);
    }
}
