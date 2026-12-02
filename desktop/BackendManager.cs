using System.Diagnostics;
using System.Text;
using System.Text.Json;

namespace Ballast.Desktop;

internal sealed record HealthCheckResult(
    bool IsHealthy,
    string Status,
    string App,
    long LatencyMs,
    string? Error);

internal sealed record BackendEnsureResult(
    bool Ready,
    bool StartedByDesktop,
    string? ErrorMessage,
    string? LogTail);

internal sealed class BackendManager : IDisposable
{
    public const string BaseUrl = "http://127.0.0.1:8870/";
    // 外网入口地址不写进源码（源码仓库是公开的）：构建时由 build_desktop.ps1 从本机的 remote_url.local.txt 生成 RemoteDefaults.g.cs。
    private static string DefaultRemoteUrl => RemoteDefaults.Url;
    public const string HealthUrl = "http://127.0.0.1:8870/api/health";
    public const int ServicePort = 8870;
    public const string DefaultBallastHome = @"N:\投资系统\系统";

    private readonly HttpClient _http;
    private readonly object _sync = new();
    private Process? _ownedProcess;
    private bool _startedByDesktop;

    public string BallastHome { get; }
    public string RunWorkbenchPath => Path.Combine(BallastHome, "run_workbench.py");
    public string PythonwPath { get; }
    public string LogFilePath { get; }
    public bool StartedByDesktop
    {
        get { lock (_sync) return _startedByDesktop; }
    }

    private BackendManager(string ballastHome)
    {
        BallastHome = ballastHome;
        PythonwPath = ResolvePythonw(BallastHome);
        LogFilePath = ResolveLogPath(BallastHome);

        var handler = new SocketsHttpHandler
        {
            UseProxy = false,
            PooledConnectionLifetime = TimeSpan.FromMinutes(2),
            ConnectTimeout = TimeSpan.FromMilliseconds(1200),
        };
        _http = new HttpClient(handler)
        {
            Timeout = TimeSpan.FromMilliseconds(1500),
        };
    }

    public static string BeijingNowString()
    {
        var bj = DateTimeOffset.UtcNow.ToOffset(TimeSpan.FromHours(8));
        return bj.ToString("yyyy-MM-dd HH:mm:ss+08:00");
    }

    public static BackendManager? FindLocalBackend(bool forceRemote)
    {
        var home = forceRemote ? null : ResolveBallastHome();
        return home is null ? null : new BackendManager(home);
    }

    public static Uri ResolveRemoteUrl()
    {
        var configPath = Path.Combine(AppContext.BaseDirectory, "Ballast.json");
        if (!File.Exists(configPath)) return new Uri(DefaultRemoteUrl);

        using var config = JsonDocument.Parse(File.ReadAllText(configPath));
        var value = config.RootElement.GetProperty("remote_url").GetString();
        if (!Uri.TryCreate(value, UriKind.Absolute, out var url) || url.Scheme is not ("https" or "http"))
            throw new FormatException($"{configPath} 中的 remote_url 必须是完整的 HTTPS 或 HTTP 地址。");

        return url;
    }

    private static string? ResolveBallastHome()
    {
        // 1. 环境变量 BALLAST_HOME 优先
        var envHome = Environment.GetEnvironmentVariable("BALLAST_HOME")?.Trim();
        if (!string.IsNullOrEmpty(envHome) && File.Exists(Path.Combine(envHome, "run_workbench.py")))
            return Path.GetFullPath(envHome);

        // 2. 同目录及上级目录查找 run_workbench.py 或 系统\run_workbench.py
        var starts = new[]
        {
            AppContext.BaseDirectory,
            Path.GetDirectoryName(Environment.ProcessPath ?? string.Empty) ?? string.Empty,
        };

        foreach (var start in starts.Distinct(StringComparer.OrdinalIgnoreCase))
        {
            if (string.IsNullOrWhiteSpace(start)) continue;
            var dir = new DirectoryInfo(start);
            for (int depth = 0; depth <= 4 && dir is not null; depth++)
            {
                if (File.Exists(Path.Combine(dir.FullName, "run_workbench.py")))
                    return dir.FullName;

                var nestedSystem = Path.Combine(dir.FullName, "系统");
                if (File.Exists(Path.Combine(nestedSystem, "run_workbench.py")))
                    return nestedSystem;

                dir = dir.Parent;
            }
        }

        // 3. 默认路径也有启动脚本时才使用本机模式
        return File.Exists(Path.Combine(DefaultBallastHome, "run_workbench.py")) ? DefaultBallastHome : null;
    }

    private static string ResolvePythonw(string ballastHome)
    {
        var venvPythonw = Path.Combine(ballastHome, ".venv", "Scripts", "pythonw.exe");
        if (File.Exists(venvPythonw)) return venvPythonw;

        var venvPython = Path.Combine(ballastHome, ".venv", "Scripts", "python.exe");
        if (File.Exists(venvPython)) return venvPython;

        return "pythonw.exe";
    }

    private static string ResolveLogPath(string ballastHome)
    {
        // 与 invest/platform/runtime/paths.py 保持一致：PROJECT_ROOT / "数据" / "runlog" / "工作台_desktop.log"
        var parent = Directory.GetParent(ballastHome)?.FullName;
        if (!string.IsNullOrEmpty(parent) && Directory.Exists(Path.Combine(parent, "数据")))
            return Path.Combine(parent, "数据", "runlog", "工作台_desktop.log");

        return Path.Combine(ballastHome, "数据", "runlog", "工作台_desktop.log");
    }

    public async Task<HealthCheckResult> ProbeHealthAsync(int timeoutMs = 1500, CancellationToken ct = default)
    {
        var sw = Stopwatch.StartNew();
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        cts.CancelAfter(timeoutMs);

        try
        {
            using var resp = await _http.GetAsync(HealthUrl, HttpCompletionOption.ResponseContentRead, cts.Token);
            sw.Stop();

            var body = await resp.Content.ReadAsStringAsync(cts.Token);
            if (!resp.IsSuccessStatusCode)
            {
                return new HealthCheckResult(false, $"http_{(int)resp.StatusCode}", string.Empty, sw.ElapsedMilliseconds,
                    $"HTTP {(int)resp.StatusCode}: {body}");
            }

            using var doc = JsonDocument.Parse(body);
            var root = doc.RootElement;
            var status = root.TryGetProperty("status", out var s) ? s.GetString() ?? string.Empty : string.Empty;
            var app = root.TryGetProperty("app", out var a) ? a.GetString() ?? string.Empty : string.Empty;

            bool ok = string.Equals(status, "ok", StringComparison.OrdinalIgnoreCase)
                      && string.Equals(app, "ballast", StringComparison.OrdinalIgnoreCase);

            return new HealthCheckResult(
                ok,
                status,
                app,
                sw.ElapsedMilliseconds,
                ok ? null : $"8870 端口响应不是 Ballast 服务（status={status}, app={app}）");
        }
        catch (OperationCanceledException) when (!ct.IsCancellationRequested)
        {
            sw.Stop();
            return new HealthCheckResult(false, "timeout", string.Empty, sw.ElapsedMilliseconds, "连接 127.0.0.1:8870 超时");
        }
        catch (Exception ex)
        {
            sw.Stop();
            return new HealthCheckResult(false, "unreachable", string.Empty, sw.ElapsedMilliseconds, ex.Message);
        }
    }

    public async Task<BackendEnsureResult> EnsureBackendReadyAsync(Action<string>? onStatus, CancellationToken ct = default)
    {
        onStatus?.Invoke("正在连接本机 Ballast 服务…");
        var firstProbe = await ProbeHealthAsync(1500, ct);
        if (firstProbe.IsHealthy)
        {
            return new BackendEnsureResult(true, StartedByDesktop, null, null);
        }

        if (!File.Exists(RunWorkbenchPath))
        {
            return new BackendEnsureResult(
                false,
                false,
                $"未找到 Ballast 工作台启动脚本：{RunWorkbenchPath}\n请确认 BALLAST_HOME 环境变量或 N:\\投资系统\\系统 目录完整。",
                null);
        }

        if (!File.Exists(PythonwPath) && !string.Equals(PythonwPath, "pythonw.exe", StringComparison.OrdinalIgnoreCase))
        {
            return new BackendEnsureResult(
                false,
                false,
                $"未找到 Ballast Python 环境：{PythonwPath}",
                null);
        }

        onStatus?.Invoke("正在后台启动 Ballast 本机服务…");
        Process launched;
        try
        {
            launched = StartHiddenBackendProcess();
        }
        catch (Exception ex)
        {
            return new BackendEnsureResult(
                false,
                false,
                $"启动本机服务失败：{ex.Message}",
                ReadLogTail(24));
        }

        var deadline = Stopwatch.StartNew();
        while (deadline.Elapsed < TimeSpan.FromSeconds(20))
        {
            ct.ThrowIfCancellationRequested();

            var probe = await ProbeHealthAsync(1200, ct);
            if (probe.IsHealthy)
            {
                return new BackendEnsureResult(true, true, null, null);
            }

            if (launched.HasExited)
            {
                int code = launched.ExitCode;
                // 可能是外部计划任务恰好同步拉起了服务，再复查一次
                var recheck = await ProbeHealthAsync(1200, ct);
                if (recheck.IsHealthy)
                {
                    lock (_sync)
                    {
                        _ownedProcess = null;
                        _startedByDesktop = false;
                    }
                    return new BackendEnsureResult(true, false, null, null);
                }

                return new BackendEnsureResult(
                    false,
                    false,
                    $"Ballast 后台进程已提前退出（退出码 {code}）。",
                    ReadLogTail(24));
            }

            int sec = Math.Max(1, (int)Math.Ceiling(deadline.Elapsed.TotalSeconds));
            onStatus?.Invoke($"正在等待 Ballast 本机服务就绪（{sec}s / 20s）…");
            await Task.Delay(250, ct);
        }

        return new BackendEnsureResult(
            false,
            true,
            "等待 20 秒后仍未收到 127.0.0.1:8870/api/health 就绪响应。",
            ReadLogTail(24));
    }

    public async Task<BackendEnsureResult> RestartBackendAsync(Action<string>? onStatus, CancellationToken ct = default)
    {
        onStatus?.Invoke("正在停止当前 Ballast 后台服务…");
        bool wasOwned;
        lock (_sync) wasOwned = _startedByDesktop && _ownedProcess is not null && !_ownedProcess.HasExited;

        if (wasOwned)
        {
            StopOwnedBackendIfAny();
            await Task.Delay(400, ct);
            return await EnsureBackendReadyAsync(onStatus, ct);
        }

        // 若由外部计划任务（InvestWorkbench / run_workbench_supervised.py）守护，
        // 仅优雅结束当前监听 8870 的 python 进程；守护进程会在 5 秒后自动拉起，否则由桌面壳补拉。
        var pids = NativeMethods.FindListeningPidsOnPort(ServicePort);
        foreach (int pid in pids)
        {
            try
            {
                using var proc = Process.GetProcessById(pid);
                var name = proc.ProcessName;
                if (name.Contains("python", StringComparison.OrdinalIgnoreCase))
                {
                    proc.Kill(entireProcessTree: true);
                    proc.WaitForExit(3000);
                }
            }
            catch
            {
                // 进程可能已退出或无权限
            }
        }

        onStatus?.Invoke("正在等待本机服务重新就绪…");
        // 先等待 6.5s 看守护进程是否自动拉起
        var waitSup = Stopwatch.StartNew();
        while (waitSup.Elapsed < TimeSpan.FromMilliseconds(6500))
        {
            ct.ThrowIfCancellationRequested();
            await Task.Delay(500, ct);
            var probe = await ProbeHealthAsync(1000, ct);
            if (probe.IsHealthy)
                return new BackendEnsureResult(true, false, null, null);
        }

        return await EnsureBackendReadyAsync(onStatus, ct);
    }

    private Process StartHiddenBackendProcess()
    {
        var logDir = Path.GetDirectoryName(LogFilePath);
        if (!string.IsNullOrEmpty(logDir))
            Directory.CreateDirectory(logDir);

        AppendLogLine($"=== {BeijingNowString()} 桌面端拉起工作台：{PythonwPath} -X utf8 -B run_workbench.py ===");

        var psi = new ProcessStartInfo
        {
            FileName = PythonwPath,
            Arguments = "-X utf8 -B run_workbench.py",
            WorkingDirectory = BallastHome,
            UseShellExecute = false,
            CreateNoWindow = true,
            WindowStyle = ProcessWindowStyle.Hidden,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
        };

        var proc = new Process { StartInfo = psi, EnableRaisingEvents = true };
        proc.OutputDataReceived += (_, e) =>
        {
            if (e.Data is not null) AppendLogLine(e.Data);
        };
        proc.ErrorDataReceived += (_, e) =>
        {
            if (e.Data is not null) AppendLogLine(e.Data);
        };
        proc.Exited += (_, _) =>
        {
            try { AppendLogLine($"=== {BeijingNowString()} 桌面端拉起的工作台已退出（退出码 {proc.ExitCode}）==="); }
            catch { }
        };

        if (!proc.Start())
            throw new InvalidOperationException("操作系统未能创建 Python 后台进程。");

        proc.BeginOutputReadLine();
        proc.BeginErrorReadLine();

        lock (_sync)
        {
            _ownedProcess = proc;
            _startedByDesktop = true;
        }

        return proc;
    }

    private readonly object _logLock = new();

    private void AppendLogLine(string line)
    {
        try
        {
            lock (_logLock)
            {
                File.AppendAllText(LogFilePath, line + Environment.NewLine, Encoding.UTF8);
            }
        }
        catch
        {
            // 日志写入失败不影响主流程
        }
    }

    public string? ReadLogTail(int maxLines = 24)
    {
        try
        {
            if (!File.Exists(LogFilePath)) return null;
            using var fs = new FileStream(LogFilePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            using var sr = new StreamReader(fs, Encoding.UTF8);
            var lines = new Queue<string>(maxLines + 1);
            while (sr.ReadLine() is { } line)
            {
                lines.Enqueue(line);
                if (lines.Count > maxLines) lines.Dequeue();
            }
            return lines.Count > 0 ? string.Join(Environment.NewLine, lines) : null;
        }
        catch
        {
            return null;
        }
    }

    /// <summary>
    /// 仅关闭由本桌面壳亲手拉起的后台进程；外部计划任务常驻服务绝不误杀。
    /// </summary>
    public void StopOwnedBackendIfAny()
    {
        Process? target;
        lock (_sync)
        {
            if (!_startedByDesktop || _ownedProcess is null) return;
            target = _ownedProcess;
            _ownedProcess = null;
            _startedByDesktop = false;
        }

        try
        {
            if (!target.HasExited)
            {
                AppendLogLine($"=== {BeijingNowString()} 桌面端退出，正在优雅关闭自启后台服务（PID {target.Id}）===");
                target.Kill(entireProcessTree: true);
                target.WaitForExit(3000);
            }
        }
        catch
        {
            // 忽略退出竞态
        }
        finally
        {
            target.Dispose();
        }
    }

    public void Dispose()
    {
        _http.Dispose();
    }
}
