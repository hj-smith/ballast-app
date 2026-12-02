using System.Drawing.Drawing2D;

namespace Ballast.Desktop;

/// <summary>
/// Ballast 暖象牙与深墨绿配色的系统托盘菜单渲染器，保持与主界面的苹果级一致质感。
/// </summary>
internal sealed class TrayMenuRenderer : ToolStripProfessionalRenderer
{
    private static readonly Color BgIvory = Color.FromArgb(252, 249, 243);
    private static readonly Color BorderLine = Color.FromArgb(220, 213, 197);
    private static readonly Color HoverEmerald = Color.FromArgb(232, 242, 238);
    private static readonly Color HoverBorder = Color.FromArgb(14, 110, 80);
    private static readonly Color SeparatorColor = Color.FromArgb(230, 224, 211);

    public TrayMenuRenderer() : base(new TrayColorTable())
    {
        RoundedEdges = true;
    }

    protected override void OnRenderToolStripBackground(ToolStripRenderEventArgs e)
    {
        using var brush = new SolidBrush(BgIvory);
        e.Graphics.FillRectangle(brush, e.AffectedBounds);
    }

    protected override void OnRenderToolStripBorder(ToolStripRenderEventArgs e)
    {
        using var pen = new Pen(BorderLine);
        var rect = new Rectangle(0, 0, e.ToolStrip.Width - 1, e.ToolStrip.Height - 1);
        e.Graphics.DrawRectangle(pen, rect);
    }

    protected override void OnRenderMenuItemBackground(ToolStripItemRenderEventArgs e)
    {
        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.AntiAlias;
        var rect = new Rectangle(5, 1, e.Item.Width - 10, e.Item.Height - 2);
        if (e.Item.Selected && e.Item.Enabled)
        {
            using var path = RoundedRect(rect, 6);
            using var fill = new SolidBrush(HoverEmerald);
            using var border = new Pen(Color.FromArgb(90, HoverBorder));
            g.FillPath(fill, path);
            g.DrawPath(border, path);
        }
    }

    protected override void OnRenderSeparator(ToolStripSeparatorRenderEventArgs e)
    {
        int y = e.Item.Height / 2;
        using var pen = new Pen(SeparatorColor);
        e.Graphics.DrawLine(pen, 12, y, e.Item.Width - 12, y);
    }

    private static GraphicsPath RoundedRect(Rectangle bounds, int radius)
    {
        int d = radius * 2;
        var path = new GraphicsPath();
        path.AddArc(bounds.X, bounds.Y, d, d, 180, 90);
        path.AddArc(bounds.Right - d, bounds.Y, d, d, 270, 90);
        path.AddArc(bounds.Right - d, bounds.Bottom - d, d, d, 0, 90);
        path.AddArc(bounds.X, bounds.Bottom - d, d, d, 90, 90);
        path.CloseFigure();
        return path;
    }

    private sealed class TrayColorTable : ProfessionalColorTable
    {
        public override Color ToolStripDropDownBackground => BgIvory;
        public override Color ImageMarginGradientBegin => BgIvory;
        public override Color ImageMarginGradientMiddle => BgIvory;
        public override Color ImageMarginGradientEnd => BgIvory;
        public override Color MenuBorder => BorderLine;
        public override Color MenuItemBorder => HoverBorder;
        public override Color MenuItemSelected => HoverEmerald;
        public override Color SeparatorDark => SeparatorColor;
        public override Color SeparatorLight => BgIvory;
    }
}
