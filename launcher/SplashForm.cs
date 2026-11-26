using System.Drawing;
using System.Windows.Forms;

namespace YukoShionji.Launcher;

/// <summary>
/// 紫苑深色启动欢迎卡片，在后台环境自检与后端拉起期间展示实时状态。
/// </summary>
internal sealed class SplashForm : Form
{
    private readonly Label _statusLabel;
    private readonly ProgressBar _progress;

    public SplashForm(Icon? appIcon)
    {
        FormBorderStyle = FormBorderStyle.None;
        StartPosition = FormStartPosition.CenterScreen;
        Size = new Size(460, 210);
        BackColor = Color.FromArgb(22, 23, 34);
        ForeColor = Color.FromArgb(241, 236, 249);
        ShowInTaskbar = true;
        TopMost = true;
        Text = "正在启动 YukoShionji Studio";
        if (appIcon is not null) Icon = appIcon;

        var borderPanel = new Panel
        {
            Dock = DockStyle.Fill,
            Padding = new Padding(26, 24, 26, 22),
            BackColor = Color.FromArgb(22, 23, 34),
        };
        borderPanel.Paint += (_, e) =>
        {
            using var pen = new Pen(Color.FromArgb(95, 72, 158), 1.5f);
            e.Graphics.DrawRectangle(pen, 0, 0, borderPanel.Width - 1, borderPanel.Height - 1);
        };

        var header = new FlowLayoutPanel
        {
            Dock = DockStyle.Top,
            Height = 74,
            FlowDirection = FlowDirection.LeftToRight,
            WrapContents = false,
            BackColor = Color.Transparent,
        };

        if (appIcon is not null)
        {
            var pic = new PictureBox
            {
                Image = new Icon(appIcon, 64, 64).ToBitmap(),
                Size = new Size(58, 58),
                SizeMode = PictureBoxSizeMode.Zoom,
                Margin = new Padding(0, 4, 16, 0),
            };
            header.Controls.Add(pic);
        }

        var titleBox = new Panel { Size = new Size(330, 68), BackColor = Color.Transparent };
        var title = new Label
        {
            Text = "YukoShionji Studio",
            Font = new Font("Microsoft YaHei UI", 16f, FontStyle.Bold),
            ForeColor = Color.FromArgb(241, 236, 249),
            AutoSize = true,
            Location = new Point(0, 4),
        };
        var subtitle = new Label
        {
            Text = "本地日语角色声学数据集与 Style-Bert-VITS2 试音工作站",
            Font = new Font("Microsoft YaHei UI", 9f, FontStyle.Regular),
            ForeColor = Color.FromArgb(172, 164, 198),
            AutoSize = true,
            Location = new Point(0, 38),
        };
        titleBox.Controls.Add(title);
        titleBox.Controls.Add(subtitle);
        header.Controls.Add(titleBox);

        _statusLabel = new Label
        {
            Text = "正在初始化本地运行环境…",
            Font = new Font("Microsoft YaHei UI", 9.5f),
            ForeColor = Color.FromArgb(207, 194, 247),
            Dock = DockStyle.Top,
            Height = 30,
            TextAlign = ContentAlignment.BottomLeft,
            Padding = new Padding(2, 10, 0, 4),
        };

        _progress = new ProgressBar
        {
            Style = ProgressBarStyle.Marquee,
            MarqueeAnimationSpeed = 28,
            Dock = DockStyle.Bottom,
            Height = 6,
        };

        var hint = new Label
        {
            Text = "v3.0 · 首次加载 CUDA 推理模块约需 2~4 秒",
            Font = new Font("Microsoft YaHei UI", 8.2f),
            ForeColor = Color.FromArgb(124, 118, 148),
            Dock = DockStyle.Bottom,
            Height = 24,
            TextAlign = ContentAlignment.MiddleLeft,
        };

        borderPanel.Controls.Add(_statusLabel);
        borderPanel.Controls.Add(header);
        borderPanel.Controls.Add(hint);
        borderPanel.Controls.Add(_progress);
        Controls.Add(borderPanel);
    }

    public void SetStatus(string text)
    {
        if (IsDisposed) return;
        if (InvokeRequired)
        {
            BeginInvoke(() => SetStatus(text));
            return;
        }
        _statusLabel.Text = text;
    }
}
