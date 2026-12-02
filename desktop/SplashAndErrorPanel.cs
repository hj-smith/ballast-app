using System.Drawing.Drawing2D;
using System.Drawing.Text;
using System.Reflection;

namespace Ballast.Desktop;

/// <summary>
/// 无闪烁原生启动页与简体中文排障页：
/// 配色严格对齐 Ballast 品牌语言（暖象牙纸底 #F6F2EA、深墨绿 #0E6E50、暗金 #B68228）。
/// </summary>
internal sealed class SplashAndErrorPanel : Panel
{
    public static readonly Color WarmIvory = Color.FromArgb(246, 242, 234);     // #F6F2EA
    public static readonly Color PaperCard = Color.FromArgb(255, 253, 248);     // #FFFDF8
    public static readonly Color DeepEmerald = Color.FromArgb(14, 110, 80);     // #0E6E50
    public static readonly Color DeepEmeraldHover = Color.FromArgb(10, 90, 65);
    public static readonly Color AntiqueGold = Color.FromArgb(182, 130, 40);    // #B68228
    public static readonly Color InkPrimary = Color.FromArgb(34, 32, 29);       // #22201D
    public static readonly Color InkSecondary = Color.FromArgb(95, 89, 80);
    public static readonly Color BorderHairline = Color.FromArgb(220, 213, 197);

    private readonly Image? _emblem;
    private readonly System.Windows.Forms.Timer _animTimer;
    private readonly Panel _errorHost;
    private readonly Label _errTitle;
    private readonly Label _errMessage;
    private readonly TextBox _errLogBox;
    private readonly Button _retryButton;
    private readonly Button _openLogButton;
    private readonly Button _openBrowserButton;

    private string _statusText = "正在连接本机 Ballast 服务…";
    private bool _isErrorMode;
    private float _phase;

    public event EventHandler? RetryClicked;
    public event EventHandler? OpenLogClicked;
    public event EventHandler? OpenBrowserClicked;

    public SplashAndErrorPanel(bool isRemote)
    {
        Dock = DockStyle.Fill;
        BackColor = WarmIvory;
        DoubleBuffered = true;
        SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);

        _emblem = LoadEmbeddedEmblem();

        // 排障页容器（默认隐藏，启动失败时展示）
        _errorHost = new Panel
        {
            Visible = false,
            Size = new Size(560, 390),
            BackColor = PaperCard,
            Padding = new Padding(28, 24, 28, 24),
        };
        _errorHost.Paint += (_, e) =>
        {
            using var pen = new Pen(BorderHairline, 1);
            e.Graphics.DrawRectangle(pen, 0, 0, _errorHost.Width - 1, _errorHost.Height - 1);
            using var topBar = new SolidBrush(DeepEmerald);
            e.Graphics.FillRectangle(topBar, 0, 0, _errorHost.Width, 4);
        };

        _errTitle = new Label
        {
            Text = "无法连接 Ballast 本机服务",
            Font = new Font("Microsoft YaHei UI", 13.5f, FontStyle.Bold),
            ForeColor = InkPrimary,
            AutoSize = false,
            Location = new Point(28, 22),
            Size = new Size(504, 30),
        };

        _errMessage = new Label
        {
            Text = string.Empty,
            Font = new Font("Microsoft YaHei UI", 9.5f, FontStyle.Regular),
            ForeColor = InkSecondary,
            AutoSize = false,
            Location = new Point(28, 56),
            Size = new Size(504, 68),
        };

        _errLogBox = new TextBox
        {
            Multiline = true,
            ReadOnly = true,
            ScrollBars = ScrollBars.Vertical,
            BorderStyle = BorderStyle.FixedSingle,
            BackColor = Color.FromArgb(250, 247, 240),
            ForeColor = InkPrimary,
            Font = new Font("Consolas", 8.75f, FontStyle.Regular),
            Location = new Point(28, 132),
            Size = new Size(504, 180),
        };

        _retryButton = CreateStyledButton("重试连接", primary: true);
        _retryButton.Location = new Point(28, 328);
        _retryButton.Size = new Size(124, 38);
        _retryButton.Click += (_, _) => RetryClicked?.Invoke(this, EventArgs.Empty);

        _openLogButton = CreateStyledButton("查看启动日志", primary: false);
        _openLogButton.Location = new Point(164, 328);
        _openLogButton.Size = new Size(126, 38);
        _openLogButton.Visible = !isRemote;
        _openLogButton.Click += (_, _) => OpenLogClicked?.Invoke(this, EventArgs.Empty);

        _openBrowserButton = CreateStyledButton("浏览器打开", primary: false);
        _openBrowserButton.Location = new Point(isRemote ? 164 : 302, 328);
        _openBrowserButton.Size = new Size(116, 38);
        _openBrowserButton.Click += (_, _) => OpenBrowserClicked?.Invoke(this, EventArgs.Empty);

        _errorHost.Controls.AddRange(new Control[]
        {
            _errTitle, _errMessage, _errLogBox, _retryButton, _openLogButton, _openBrowserButton
        });
        Controls.Add(_errorHost);

        Resize += (_, _) => CenterErrorCard();

        _animTimer = new System.Windows.Forms.Timer { Interval = 28 };
        _animTimer.Tick += (_, _) =>
        {
            if (!Visible || _isErrorMode) return;
            _phase = (_phase + 0.024f) % 1.0f;
            Invalidate();
        };
        _animTimer.Start();
    }

    private static Button CreateStyledButton(string text, bool primary)
    {
        var btn = new Button
        {
            Text = text,
            FlatStyle = FlatStyle.Flat,
            Font = new Font("Microsoft YaHei UI", 9.5f, primary ? FontStyle.Bold : FontStyle.Regular),
            BackColor = primary ? DeepEmerald : WarmIvory,
            ForeColor = primary ? Color.White : InkPrimary,
            Cursor = Cursors.Hand,
        };
        btn.FlatAppearance.BorderSize = primary ? 0 : 1;
        btn.FlatAppearance.BorderColor = BorderHairline;
        btn.FlatAppearance.MouseOverBackColor = primary ? DeepEmeraldHover : Color.FromArgb(238, 232, 220);
        return btn;
    }

    private void CenterErrorCard()
    {
        if (!_errorHost.Visible) return;
        int x = Math.Max(16, (Width - _errorHost.Width) / 2);
        int y = Math.Max(16, (Height - _errorHost.Height) / 2);
        _errorHost.Location = new Point(x, y);
    }

    public void ShowLoading(string status)
    {
        _isErrorMode = false;
        _statusText = status;
        _errorHost.Visible = false;
        Visible = true;
        BringToFront();
        if (!_animTimer.Enabled) _animTimer.Start();
        Invalidate();
    }

    public void UpdateStatus(string status)
    {
        _statusText = status;
        if (Visible && !_isErrorMode) Invalidate();
    }

    public void ShowError(string title, string detail, string? diagnostics)
    {
        _isErrorMode = true;
        _animTimer.Stop();
        _errTitle.Text = title;
        _errMessage.Text = detail;
        _errLogBox.Text = diagnostics ?? string.Empty;
        _errLogBox.Visible = !string.IsNullOrWhiteSpace(diagnostics);
        _errorHost.Visible = true;
        CenterErrorCard();
        Visible = true;
        BringToFront();
        Invalidate();
    }

    public void HideSplash()
    {
        _animTimer.Stop();
        Visible = false;
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        base.OnPaint(e);
        if (_isErrorMode) return;

        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.AntiAlias;
        g.InterpolationMode = InterpolationMode.HighQualityBicubic;
        g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;

        float cx = Width / 2f;
        float cy = Height / 2f - 24f;

        // 柔和径向暖光晕，打破平白底板
        float haloR = 140f;
        using (var haloPath = new GraphicsPath())
        {
            haloPath.AddEllipse(cx - haloR, cy - 60f - haloR, haloR * 2, haloR * 2);
            using var pgb = new PathGradientBrush(haloPath)
            {
                CenterColor = Color.FromArgb(30, AntiqueGold),
                SurroundColors = new[] { Color.FromArgb(0, WarmIvory) },
            };
            g.FillPath(pgb, haloPath);
        }

        // 品牌徽章
        const int emblemSize = 84;
        var emblemRect = new RectangleF(cx - emblemSize / 2f, cy - 102f, emblemSize, emblemSize);
        if (_emblem is not null)
        {
            g.DrawImage(_emblem, emblemRect);
        }
        else
        {
            using var b = new SolidBrush(DeepEmerald);
            g.FillEllipse(b, emblemRect);
        }

        // 主标题与副标题
        using var titleFont = new Font("Segoe UI", 22f, FontStyle.Bold);
        using var subFont = new Font("Microsoft YaHei UI", 10.2f, FontStyle.Regular);
        using var statusFont = new Font("Microsoft YaHei UI", 9.5f, FontStyle.Regular);
        using var inkBrush = new SolidBrush(InkPrimary);
        using var subBrush = new SolidBrush(AntiqueGold);
        using var statusBrush = new SolidBrush(InkSecondary);
        using var sf = new StringFormat { Alignment = StringAlignment.Center };

        g.DrawString("Ballast", titleFont, inkBrush, cx, cy - 6f, sf);
        g.DrawString("压舱石 · 投资工作台", subFont, subBrush, cx, cy + 32f, sf);

        // 细腻进度轨道（深墨绿 + 暗金高光滑块）
        float trackW = 224f;
        float trackH = 4f;
        float trackX = cx - trackW / 2f;
        float trackY = cy + 68f;

        using (var trackBg = new SolidBrush(Color.FromArgb(224, 218, 205)))
        using (var trackPath = PillPath(trackX, trackY, trackW, trackH))
        {
            g.FillPath(trackBg, trackPath);
        }

        float barW = 78f;
        float travel = trackW + barW;
        float barX = trackX - barW + travel * _phase;
        var clipState = g.Save();
        using (var trackPath = PillPath(trackX, trackY, trackW, trackH))
        {
            g.SetClip(trackPath);
            using var grad = new LinearGradientBrush(
                new PointF(barX, trackY),
                new PointF(barX + barW, trackY),
                DeepEmerald,
                AntiqueGold);
            g.FillRectangle(grad, barX, trackY, barW, trackH);
        }
        g.Restore(clipState);

        g.DrawString(_statusText, statusFont, statusBrush, cx, cy + 84f, sf);
    }

    private static GraphicsPath PillPath(float x, float y, float w, float h)
    {
        var path = new GraphicsPath();
        path.AddArc(x, y, h, h, 90, 180);
        path.AddArc(x + w - h, y, h, h, 270, 180);
        path.CloseFigure();
        return path;
    }

    private static Image? LoadEmbeddedEmblem()
    {
        try
        {
            var asm = Assembly.GetExecutingAssembly();
            using var stream = asm.GetManifestResourceStream("Ballast.Desktop.assets.ballast_256.png");
            if (stream is null) return null;
            using var temp = Image.FromStream(stream);
            return new Bitmap(temp);
        }
        catch
        {
            return null;
        }
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            _animTimer.Stop();
            _animTimer.Dispose();
            _emblem?.Dispose();
        }
        base.Dispose(disposing);
    }
}
