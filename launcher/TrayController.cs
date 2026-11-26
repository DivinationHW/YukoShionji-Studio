using System.Drawing;
using System.IO;
using System.Windows.Forms;

namespace YukoShionji.Launcher;

/// <summary>
/// 右下角系统托盘管家：浏览器快速打开、状态悬停展示、一键释放显存、目录直达与安全退出。
/// </summary>
internal sealed class TrayController : IDisposable
{
    private readonly ProjectRoot _root;
    private readonly BackendSupervisor _supervisor;
    private readonly LogViewerForm _logViewer;
    private readonly NotifyIcon _notifyIcon;
    private readonly System.Windows.Forms.Timer _pollTimer;

    private bool _exiting;

    public TrayController(
        ProjectRoot root,
        BackendSupervisor supervisor,
        LogViewerForm logViewer,
        Icon? appIcon)
    {
        _root = root;
        _supervisor = supervisor;
        _logViewer = logViewer;

        _notifyIcon = new NotifyIcon
        {
            Icon = appIcon ?? SystemIcons.Application,
            Text = "YukoShionji Studio · 运行中",
            Visible = true,
            ContextMenuStrip = BuildMenu(),
        };

        _notifyIcon.DoubleClick += (_, _) => ShortcutHelper.OpenInDefaultBrowser(_supervisor.BaseUrl);

        _pollTimer = new System.Windows.Forms.Timer { Interval = 5000 };
        _pollTimer.Tick += async (_, _) => await RefreshStatusTooltipAsync();
        _pollTimer.Start();
        _ = RefreshStatusTooltipAsync();
    }

    public void ShowBalloon(string title, string text, ToolTipIcon icon = ToolTipIcon.Info)
    {
        try
        {
            _notifyIcon.ShowBalloonTip(3500, title, text, icon);
        }
        catch { }
    }

    private ContextMenuStrip BuildMenu()
    {
        var menu = new ContextMenuStrip();

        var openBrowser = new ToolStripMenuItem("在浏览器中打开工作站") { Font = new Font(menu.Font, FontStyle.Bold) };
        openBrowser.Click += (_, _) => ShortcutHelper.OpenInDefaultBrowser(_supervisor.BaseUrl);

        var releaseVram = new ToolStripMenuItem("立即释放显卡显存");
        releaseVram.Click += async (_, _) => await HandleReleaseVramAsync();

        var dirsMenu = new ToolStripMenuItem("快捷打开目录");
        AddDirMenuItem(dirsMenu, "原始番剧目录 (data/sources)", _root.DataSources);
        AddDirMenuItem(dirsMenu, "参考干声目录 (data/references)", _root.DataReferences);
        AddDirMenuItem(dirsMenu, "导出数据集成品 (data/exports)", _root.DataExports);
        AddDirMenuItem(dirsMenu, "微调权重目录 (runs)", _root.RunsDir);
        AddDirMenuItem(dirsMenu, "运行日志目录 (logs)", _root.LogsDir);

        var viewLogs = new ToolStripMenuItem("查看实时日志");
        viewLogs.Click += (_, _) => _logViewer.ShowAndScroll();

        var desktopShortcut = new ToolStripMenuItem("创建桌面快捷方式");
        desktopShortcut.Click += (_, _) => HandleCreateShortcut();

        var restartBackend = new ToolStripMenuItem("重启后台服务");
        restartBackend.Click += async (_, _) => await HandleRestartAsync();

        var exitItem = new ToolStripMenuItem("安全退出 YukoShionji");
        exitItem.Click += async (_, _) => await ExitApplicationAsync();

        menu.Items.AddRange(new ToolStripItem[]
        {
            openBrowser,
            new ToolStripSeparator(),
            releaseVram,
            dirsMenu,
            new ToolStripSeparator(),
            viewLogs,
            desktopShortcut,
            restartBackend,
            new ToolStripSeparator(),
            exitItem,
        });
        return menu;
    }

    private void AddDirMenuItem(ToolStripMenuItem parent, string label, string dirPath)
    {
        var item = new ToolStripMenuItem(label);
        item.Click += (_, _) =>
        {
            try
            {
                Directory.CreateDirectory(dirPath);
                ShortcutHelper.OpenFolderInExplorer(dirPath);
            }
            catch (Exception ex)
            {
                MessageBox.Show(ex.Message, "无法打开目录", MessageBoxButtons.OK, MessageBoxIcon.Warning);
            }
        };
        parent.DropDownItems.Add(item);
    }

    private async Task RefreshStatusTooltipAsync()
    {
        if (_exiting) return;
        var snap = await _supervisor.GetHealthAsync();
        string tip = snap is null
            ? $"YukoShionji · 端口 {_supervisor.Port} 连接中"
            : $"YukoShionji v{snap.Version} · 排队 {snap.Queued} · 保留 {snap.Kept} 句";
        if (tip.Length > 60) tip = tip[..60];
        _notifyIcon.Text = tip;
    }

    private async Task HandleReleaseVramAsync()
    {
        try
        {
            var msg = await _supervisor.ReleaseVramAsync();
            ShowBalloon("显存已释放", msg);
        }
        catch (Exception ex)
        {
            ShowBalloon("释放显存失败", ex.Message, ToolTipIcon.Warning);
        }
    }

    private void HandleCreateShortcut()
    {
        try
        {
            var exePath = Environment.ProcessPath ?? Application.ExecutablePath;
            ShortcutHelper.CreateDesktopShortcut(exePath, _root.RootDir);
            ShowBalloon("桌面快捷方式已创建", $"已生成：{ShortcutHelper.DesktopShortcutPath}");
        }
        catch (Exception ex)
        {
            MessageBox.Show(ex.Message, "创建快捷方式失败", MessageBoxButtons.OK, MessageBoxIcon.Warning);
        }
    }

    private async Task HandleRestartAsync()
    {
        try
        {
            _notifyIcon.Text = "YukoShionji · 正在重启后台…";
            await _supervisor.RestartAsync();
            ShowBalloon("后台服务已重启", $"工作站已在端口 {_supervisor.Port} 恢复运行，浏览器页面刷新即可。");
        }
        catch (Exception ex)
        {
            MessageBox.Show($"重启失败：{ex.Message}", "YukoShionji Studio", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }

    public async Task ExitApplicationAsync()
    {
        if (_exiting) return;
        _exiting = true;
        _pollTimer.Stop();
        _notifyIcon.Text = "YukoShionji · 正在安全退出…";

        try
        {
            await _supervisor.StopGracefullyAsync();
        }
        finally
        {
            _notifyIcon.Visible = false;
            Application.ExitThread();
        }
    }

    public void Dispose()
    {
        _pollTimer.Dispose();
        _notifyIcon.Dispose();
    }
}
