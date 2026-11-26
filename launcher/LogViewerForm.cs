using System.Drawing;
using System.IO;
using System.Windows.Forms;

namespace YukoShionji.Launcher;

/// <summary>
/// 实时后端输出日志查看器，便于非专业用户一键复制报错信息或直达日志文件夹。
/// </summary>
internal sealed class LogViewerForm : Form
{
    private readonly BackendSupervisor _supervisor;
    private readonly ProjectRoot _root;
    private readonly TextBox _textBox;
    private readonly CheckBox _autoScroll;

    public LogViewerForm(BackendSupervisor supervisor, ProjectRoot root, Icon? appIcon)
    {
        _supervisor = supervisor;
        _root = root;

        Text = "YukoShionji Studio - 运行日志";
        Size = new Size(920, 560);
        MinimumSize = new Size(640, 380);
        StartPosition = FormStartPosition.CenterScreen;
        BackColor = Color.FromArgb(24, 25, 34);
        ForeColor = Color.FromArgb(230, 232, 240);
        if (appIcon is not null) Icon = appIcon;

        _textBox = new TextBox
        {
            Dock = DockStyle.Fill,
            Multiline = true,
            ReadOnly = true,
            ScrollBars = ScrollBars.Both,
            WordWrap = false,
            Font = new Font("Consolas", 9.5f),
            BackColor = Color.FromArgb(18, 19, 26),
            ForeColor = Color.FromArgb(218, 222, 236),
            BorderStyle = BorderStyle.None,
        };

        _autoScroll = new CheckBox
        {
            Text = "自动滚到底部",
            Checked = true,
            AutoSize = true,
            ForeColor = Color.FromArgb(210, 212, 224),
            Font = new Font("Microsoft YaHei UI", 9f),
            Margin = new Padding(12, 5, 0, 0),
        };

        var toolbar = new FlowLayoutPanel
        {
            Dock = DockStyle.Top,
            Height = 44,
            Padding = new Padding(10, 8, 10, 6),
            BackColor = Color.FromArgb(31, 33, 46),
            WrapContents = false,
        };

        var copyBtn = MakeButton("复制全部日志");
        copyBtn.Click += (_, _) =>
        {
            if (!string.IsNullOrEmpty(_textBox.Text))
            {
                Clipboard.SetText(_textBox.Text);
                MessageBox.Show(this, "已将当前日志复制到剪贴板。", "YukoShionji", MessageBoxButtons.OK, MessageBoxIcon.Information);
            }
        };

        var openDirBtn = MakeButton("打开日志目录");
        openDirBtn.Click += (_, _) =>
        {
            try
            {
                Directory.CreateDirectory(_root.LogsDir);
                ShortcutHelper.OpenFolderInExplorer(_root.LogsDir);
            }
            catch (Exception ex)
            {
                MessageBox.Show(this, ex.Message, "打开失败", MessageBoxButtons.OK, MessageBoxIcon.Warning);
            }
        };

        var clearBtn = MakeButton("清空显示");
        clearBtn.Click += (_, _) =>
        {
            _supervisor.ClearBufferedLogs();
            _textBox.Clear();
        };

        toolbar.Controls.AddRange(new Control[] { copyBtn, openDirBtn, clearBtn, _autoScroll });

        Controls.Add(_textBox);
        Controls.Add(toolbar);

        _supervisor.LogReceived += OnLogReceived;
        FormClosing += (_, e) =>
        {
            if (e.CloseReason == CloseReason.UserClosing)
            {
                e.Cancel = true;
                Hide();
            }
        };
    }

    public void ShowAndScroll()
    {
        if (_textBox.TextLength == 0)
        {
            var lines = _supervisor.GetBufferedLogs();
            if (lines.Count > 0)
            {
                _textBox.Text = string.Join(Environment.NewLine, lines) + Environment.NewLine;
            }
        }
        if (!Visible) Show();
        if (WindowState == FormWindowState.Minimized) WindowState = FormWindowState.Normal;
        Activate();
        _textBox.SelectionStart = _textBox.TextLength;
        _textBox.ScrollToCaret();
    }

    private void OnLogReceived(string line)
    {
        if (IsDisposed || !IsHandleCreated) return;
        BeginInvoke(() =>
        {
            if (_textBox.TextLength > 500_000)
            {
                _textBox.Text = _textBox.Text[^200_000..];
            }
            _textBox.AppendText(line + Environment.NewLine);
            if (_autoScroll.Checked)
            {
                _textBox.SelectionStart = _textBox.TextLength;
                _textBox.ScrollToCaret();
            }
        });
    }

    private static Button MakeButton(string text)
    {
        return new Button
        {
            Text = text,
            AutoSize = true,
            FlatStyle = FlatStyle.Flat,
            BackColor = Color.FromArgb(52, 54, 74),
            ForeColor = Color.FromArgb(236, 236, 246),
            Font = new Font("Microsoft YaHei UI", 8.8f),
            Padding = new Padding(8, 2, 8, 2),
            Margin = new Padding(0, 0, 8, 0),
        };
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            _supervisor.LogReceived -= OnLogReceived;
        }
        base.Dispose(disposing);
    }
}
