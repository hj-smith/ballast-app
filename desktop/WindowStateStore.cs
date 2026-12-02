using System.Text.Json;

namespace Ballast.Desktop;

internal sealed class WindowStateData
{
    public int X { get; set; } = int.MinValue;
    public int Y { get; set; } = int.MinValue;
    public int Width { get; set; } = 1380;
    public int Height { get; set; } = 880;
    public bool IsMaximized { get; set; }
    public double ZoomFactor { get; set; } = 1.0;
    public bool HasShownMinimizeTip { get; set; }
}

internal static class WindowStateStore
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
    };

    public static string AppDataDir =>
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Ballast");

    public static string WebView2UserDataDir => Path.Combine(AppDataDir, "WebView2");

    public static string StateFilePath => Path.Combine(AppDataDir, "window.json");

    public static WindowStateData Load()
    {
        try
        {
            if (File.Exists(StateFilePath))
            {
                var raw = File.ReadAllText(StateFilePath);
                var data = JsonSerializer.Deserialize<WindowStateData>(raw);
                if (data is not null)
                {
                    data.Width = Math.Clamp(data.Width, 900, 3840);
                    data.Height = Math.Clamp(data.Height, 620, 2160);
                    data.ZoomFactor = Math.Clamp(data.ZoomFactor <= 0 ? 1.0 : data.ZoomFactor, 0.5, 2.0);
                    return data;
                }
            }
        }
        catch
        {
            // 损坏的窗口状态文件不阻塞启动，回退默认尺寸
        }

        return new WindowStateData();
    }

    public static void Save(WindowStateData data)
    {
        try
        {
            Directory.CreateDirectory(AppDataDir);
            var tmp = StateFilePath + ".tmp";
            File.WriteAllText(tmp, JsonSerializer.Serialize(data, JsonOptions));
            File.Move(tmp, StateFilePath, overwrite: true);
        }
        catch
        {
            // 忽略瞬时文件锁
        }
    }

    public static void ApplyToForm(Form form, WindowStateData data)
    {
        var primary = Screen.PrimaryScreen?.WorkingArea ?? new Rectangle(0, 0, 1440, 900);
        int width = Math.Min(data.Width, Math.Max(900, (int)(primary.Width * 0.92)));
        int height = Math.Min(data.Height, Math.Max(620, (int)(primary.Height * 0.92)));
        form.Size = new Size(width, height);

        if (data.X != int.MinValue && data.Y != int.MinValue)
        {
            var candidate = new Rectangle(data.X, data.Y, width, height);
            bool visibleOnAnyScreen = Screen.AllScreens.Any(s =>
            {
                var inter = Rectangle.Intersect(s.WorkingArea, candidate);
                return inter.Width >= 240 && inter.Height >= 160;
            });

            if (visibleOnAnyScreen)
            {
                form.StartPosition = FormStartPosition.Manual;
                form.Location = new Point(data.X, data.Y);
            }
            else
            {
                form.StartPosition = FormStartPosition.CenterScreen;
            }
        }
        else
        {
            form.StartPosition = FormStartPosition.CenterScreen;
        }

        if (data.IsMaximized)
        {
            form.WindowState = FormWindowState.Maximized;
        }
    }
}
