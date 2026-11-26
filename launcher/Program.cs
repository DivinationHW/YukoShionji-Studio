using System.Drawing;
using System.IO;
using System.IO.Pipes;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Windows.Forms;

namespace YukoShionji.Launcher;

internal static class Program
{
    [STAThread]
    private static int Main(string[] args)
    {
        if (args.Length > 0 && args[0].Equals("--self-check", StringComparison.OrdinalIgnoreCase))
        {
            string? outPath = args.Length > 1 ? args[1] : null;
            return RunSelfCheck(outPath);
        }

        ApplicationConfiguration.Initialize();
        Application.SetHighDpiMode(HighDpiMode.PerMonitorV2);

        var root = ProjectRoot.Locate();
        if (root is null)
        {
            MessageBox.Show(
                "未能在当前或上级目录中找到 YukoShionji 项目核心文件（app\\__main__.py）。\n\n请将 YukoShionji.exe 放置在项目根目录运行。",
                "YukoShionji Studio - 找不到项目目录",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error);
            return 1;
        }

        var idHash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(root.RootDir.ToLowerInvariant())))[..12];
        string mutexName = $@"Local\YukoShionji_Studio_{idHash}";
        string pipeName = $"YukoShionji_Studio_Pipe_{idHash}";

        using var mutex = new Mutex(initiallyOwned: true, mutexName, out bool isPrimary);
        if (!isPrimary)
        {
            NotifyExistingInstance(pipeName);
            return 0;
        }

        Icon? appIcon = LoadExeIcon();
        using var supervisor = new BackendSupervisor(root);
        using var logViewer = new LogViewerForm(supervisor, root, appIcon);

        using var splash = new SplashForm(appIcon);
        splash.Show();
        splash.Refresh();

        try
        {
            var startTask = Task.Run(() => supervisor.StartAsync(msg => splash.SetStatus(msg)));
            while (!startTask.IsCompleted)
            {
                Application.DoEvents();
                Thread.Sleep(25);
            }
            startTask.GetAwaiter().GetResult();
        }
        catch (Exception ex)
        {
            splash.Close();
            var res = MessageBox.Show(
                $"启动失败：{ex.Message}\n\n是否打开运行日志查看器？",
                "YukoShionji Studio 启动异常",
                MessageBoxButtons.YesNo,
                MessageBoxIcon.Error);
            if (res == DialogResult.Yes)
            {
                logViewer.ShowAndScroll();
                Application.Run(logViewer);
            }
            return 1;
        }

        using var tray = new TrayController(root, supervisor, logViewer, appIcon);
        using var pipeCts = new CancellationTokenSource();
        var pipeTask = ListenWakeupPipeAsync(pipeName, supervisor, pipeCts.Token);

        splash.Close();
        ShortcutHelper.OpenInDefaultBrowser(supervisor.BaseUrl);
        tray.ShowBalloon(
            "YukoShionji 已在浏览器打开",
            "后台引擎常驻右下角托盘运行，右键可释放显存、打开目录或安全退出。");

        Application.Run();

        pipeCts.Cancel();
        try { pipeTask.Wait(300); } catch { }
        supervisor.StopGracefullyAsync().GetAwaiter().GetResult();
        return 0;
    }

    private static int RunSelfCheck(string? outPath)
    {
        var root = ProjectRoot.Locate();
        bool hasPython = root is not null && File.Exists(root.VenvPython);
        bool hasFrontend = root is not null && File.Exists(root.FrontendIndex);
        int port = BackendSupervisor.PreferredPort();
        bool external = false;

        if (root is not null)
        {
            try
            {
                using var sup = new BackendSupervisor(root);
                var resolved = sup.ResolvePortAsync(port).GetAwaiter().GetResult();
                port = resolved.Port;
                external = resolved.IsExternal;
            }
            catch { }
        }

        bool ok = root is not null && hasPython && hasFrontend;
        var payload = JsonSerializer.Serialize(new
        {
            ok,
            mode = "tray-browser",
            root = root?.RootDir,
            python_ready = hasPython,
            frontend_ready = hasFrontend,
            port,
            external_instance = external,
            logs_dir = root?.LogsDir,
        }, new JsonSerializerOptions { WriteIndented = true });

        Console.WriteLine(payload);
        if (!string.IsNullOrWhiteSpace(outPath))
        {
            var dir = Path.GetDirectoryName(Path.GetFullPath(outPath));
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            File.WriteAllText(outPath, payload, Encoding.UTF8);
        }
        return ok ? 0 : 1;
    }

    private static Icon? LoadExeIcon()
    {
        try
        {
            var path = Environment.ProcessPath ?? Application.ExecutablePath;
            return Icon.ExtractAssociatedIcon(path);
        }
        catch
        {
            return null;
        }
    }

    private static void NotifyExistingInstance(string pipeName)
    {
        try
        {
            using var client = new NamedPipeClientStream(".", pipeName, PipeDirection.Out);
            client.Connect(1500);
            using var writer = new StreamWriter(client, Encoding.UTF8) { AutoFlush = true };
            writer.WriteLine("SHOW");
        }
        catch
        {
            // 若已有实例正在初始化，忽略唤醒超时
        }
    }

    private static async Task ListenWakeupPipeAsync(string pipeName, BackendSupervisor supervisor, CancellationToken ct)
    {
        while (!ct.IsCancellationRequested)
        {
            try
            {
                using var server = new NamedPipeServerStream(
                    pipeName,
                    PipeDirection.In,
                    1,
                    PipeTransmissionMode.Byte,
                    PipeOptions.Asynchronous);
                await server.WaitForConnectionAsync(ct);
                using var reader = new StreamReader(server, Encoding.UTF8);
                var cmd = await reader.ReadLineAsync(ct);
                if (cmd == "SHOW")
                {
                    ShortcutHelper.OpenInDefaultBrowser(supervisor.BaseUrl);
                }
            }
            catch (OperationCanceledException)
            {
                break;
            }
            catch
            {
                await Task.Delay(200, ct);
            }
        }
    }
}
