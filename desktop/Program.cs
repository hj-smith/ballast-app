using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using Microsoft.Web.WebView2.Core;

namespace Ballast.Desktop;

internal static class Program
{
    [STAThread]
    private static int Main(string[] args)
    {
        bool forceRemote = args.Contains("--force-remote", StringComparer.OrdinalIgnoreCase);

        // 1. 命令行无头自检模式：Ballast.exe --probe
        if (args.Any(a => string.Equals(a, "--probe", StringComparison.OrdinalIgnoreCase)
                       || string.Equals(a, "-probe", StringComparison.OrdinalIgnoreCase)))
        {
            return RunProbeMode(forceRemote);
        }

        // 2. 优雅退出已有实例：Ballast.exe --exit
        if (args.Any(a => string.Equals(a, "--exit", StringComparison.OrdinalIgnoreCase)))
        {
            bool sent = SingleInstanceManager.NotifyExistingInstance("EXIT");
            return sent ? 0 : 0;
        }

        string initialPath = ParseNavigateArg(args) ?? "/";

        // 3. 单实例互斥与已有窗口唤醒
        using var singleInstance = new SingleInstanceManager();
        if (!singleInstance.TryAcquirePrimary())
        {
            var cmd = string.Equals(initialPath, "/", StringComparison.Ordinal)
                ? "SHOW"
                : $"NAV:{initialPath}";
            SingleInstanceManager.NotifyExistingInstance(cmd);
            return 0;
        }

        ApplicationConfiguration.Initialize();

        using var backend = BackendManager.FindLocalBackend(forceRemote);
        var serviceUrl = backend is null ? BackendManager.ResolveRemoteUrl() : new Uri(BackendManager.BaseUrl);
        using var mainForm = new MainForm(backend, serviceUrl, initialPath);

        singleInstance.StartListening(cmd => mainForm.HandleIpcCommand(cmd));
        Application.Run(mainForm);
        return 0;
    }

    private static string? ParseNavigateArg(string[] args)
    {
        for (int i = 0; i < args.Length; i++)
        {
            if (string.Equals(args[i], "--navigate", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                return args[i + 1];
            if (args[i].StartsWith("--navigate=", StringComparison.OrdinalIgnoreCase))
                return args[i].Substring("--navigate=".Length);
        }
        return null;
    }

    private static int RunProbeMode(bool forceRemote)
    {
        bool attachedConsole = false;
        if (!Console.IsOutputRedirected)
        {
            attachedConsole = NativeMethods.AttachConsole(NativeMethods.ATTACH_PARENT_PROCESS);
        }

        try
        {
            string? webView2Version = null;
            string? webView2Error = null;
            try
            {
                webView2Version = CoreWebView2Environment.GetAvailableBrowserVersionString();
            }
            catch (Exception ex)
            {
                webView2Error = ex.Message;
            }

            bool webView2Ok = !string.IsNullOrWhiteSpace(webView2Version);

            using var backend = BackendManager.FindLocalBackend(forceRemote);
            var serviceUrl = backend is null ? BackendManager.ResolveRemoteUrl() : new Uri(BackendManager.BaseUrl);
            bool runWorkbenchExists = backend is not null && File.Exists(backend.RunWorkbenchPath);
            bool pythonwExists = backend is not null && File.Exists(backend.PythonwPath);
            var health = backend?.ProbeHealthAsync(1500).GetAwaiter().GetResult();

            var issues = new List<string>();
            if (!webView2Ok) issues.Add($"WebView2 Runtime 不可用: {webView2Error ?? "未安装"}");
            if (backend is not null)
            {
                if (!runWorkbenchExists) issues.Add($"未找到工作台入口: {backend.RunWorkbenchPath}");
                if (!pythonwExists) issues.Add($"未找到 Python 解释器: {backend.PythonwPath}");
            }
            if (health is { IsHealthy: false }) issues.Add($"本机 8870 服务健康检查未通过: {health.Error ?? health.Status}");

            bool overallOk = issues.Count == 0;

            var payload = new
            {
                ok = overallOk,
                app = "ballast-desktop",
                version = "1.0.0",
                timestamp_bj = BackendManager.BeijingNowString(),
                webview2_available = webView2Ok,
                webview2_version = webView2Version ?? string.Empty,
                mode = backend is null ? "remote" : "local",
                ballast_home = backend?.BallastHome,
                run_workbench_exists = runWorkbenchExists,
                pythonw_path = backend?.PythonwPath,
                pythonw_exists = pythonwExists,
                log_file = backend?.LogFilePath,
                service_url = serviceUrl.AbsoluteUri,
                health = health is { IsHealthy: true } ? "ok" : health?.Status ?? "not_checked",
                health_app = health?.App,
                health_latency_ms = health?.LatencyMs,
                user_data_dir = WindowStateStore.WebView2UserDataDir,
                issues,
            };

            var json = JsonSerializer.Serialize(payload, new JsonSerializerOptions
            {
                WriteIndented = true,
                Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
            });
            using var stdout = new StreamWriter(Console.OpenStandardOutput(), new UTF8Encoding(encoderShouldEmitUTF8Identifier: false))
            {
                AutoFlush = true,
            };
            stdout.WriteLine(json);
            return overallOk ? 0 : 1;
        }
        finally
        {
            if (attachedConsole)
                NativeMethods.FreeConsole();
        }
    }
}
