using System.IO.Pipes;
using System.Text;

namespace Ballast.Desktop;

internal sealed class SingleInstanceManager : IDisposable
{
    private const string MutexName = @"Local\Ballast.Desktop.SingleInstance.v1";
    private const string PipeName = "Ballast.Desktop.Ipc.v1";
    public const string MainWindowTitlePrefix = "Ballast";

    private Mutex? _mutex;
    private CancellationTokenSource? _pipeCts;
    private Task? _pipeTask;

    public bool IsPrimaryInstance { get; private set; }

    public bool TryAcquirePrimary()
    {
        _mutex = new Mutex(initiallyOwned: true, name: MutexName, out bool createdNew);
        IsPrimaryInstance = createdNew;
        return createdNew;
    }

    public void StartListening(Action<string> onCommand)
    {
        if (!IsPrimaryInstance) return;

        _pipeCts = new CancellationTokenSource();
        var ct = _pipeCts.Token;

        _pipeTask = Task.Run(async () =>
        {
            while (!ct.IsCancellationRequested)
            {
                try
                {
                    await using var server = new NamedPipeServerStream(
                        PipeName,
                        PipeDirection.In,
                        maxNumberOfServerInstances: 2,
                        PipeTransmissionMode.Byte,
                        PipeOptions.Asynchronous);

                    await server.WaitForConnectionAsync(ct);
                    using var reader = new StreamReader(server, Encoding.UTF8);
                    var cmd = (await reader.ReadToEndAsync(ct)).Trim();
                    if (!string.IsNullOrEmpty(cmd))
                    {
                        onCommand(cmd);
                    }
                }
                catch (OperationCanceledException)
                {
                    break;
                }
                catch
                {
                    await Task.Delay(200, ct).ConfigureAwait(false);
                }
            }
        }, ct);
    }

    public static bool NotifyExistingInstance(string command = "SHOW")
    {
        try
        {
            NativeMethods.AllowSetForegroundWindow(NativeMethods.ASFW_ANY);
            using var client = new NamedPipeClientStream(".", PipeName, PipeDirection.Out, PipeOptions.None);
            client.Connect(timeout: 1500);
            using var writer = new StreamWriter(client, new UTF8Encoding(false)) { AutoFlush = true };
            writer.Write(command);
            return true;
        }
        catch
        {
            // 管道暂不可用时，回退 Win32 FindWindow 唤醒已有窗口
            if (string.Equals(command, "SHOW", StringComparison.OrdinalIgnoreCase))
            {
                var hwnd = NativeMethods.FindWindow(null, "Ballast · 压舱石");
                if (hwnd != IntPtr.Zero)
                {
                    if (NativeMethods.IsIconic(hwnd))
                        NativeMethods.ShowWindow(hwnd, NativeMethods.SW_RESTORE);
                    else
                        NativeMethods.ShowWindow(hwnd, NativeMethods.SW_SHOW);
                    NativeMethods.SetForegroundWindow(hwnd);
                    return true;
                }
            }
            return false;
        }
    }

    public void Dispose()
    {
        try
        {
            _pipeCts?.Cancel();
            _pipeCts?.Dispose();
        }
        catch { }

        if (_mutex is not null)
        {
            try
            {
                if (IsPrimaryInstance) _mutex.ReleaseMutex();
            }
            catch { }
            _mutex.Dispose();
            _mutex = null;
        }
    }
}
