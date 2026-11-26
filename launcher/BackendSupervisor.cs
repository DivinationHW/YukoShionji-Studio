using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Http;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;

namespace YukoShionji.Launcher;

internal sealed record HealthSnapshot(
    string Version,
    int Sources,
    int Kept,
    int Queued,
    int Running,
    int Failed);

/// <summary>
/// 托管本地 Python FastAPI 服务生命周期、端口探测、日志落盘与显存/停机运维调用。
/// </summary>
internal sealed class BackendSupervisor : IDisposable
{
    private const int MaxBufferedLines = 2000;

    private readonly ProjectRoot _root;
    private readonly HttpClient _http;
    private readonly JobObject _job = new();
    private readonly object _logLock = new();
    private readonly Queue<string> _logBuffer = new();

    private Process? _proc;
    private StreamWriter? _logWriter;
    private string? _logDateKey;

    public int Port { get; private set; } = 8770;
    public bool IsExternalInstance { get; private set; }
    public string BaseUrl => $"http://127.0.0.1:{Port}";

    public event Action<string>? LogReceived;

    public BackendSupervisor(ProjectRoot root)
    {
        _root = root;
        // 严禁走系统代理，确保本机回环请求直连
        _http = new HttpClient(new HttpClientHandler { UseProxy = false })
        {
            Timeout = TimeSpan.FromSeconds(4),
        };
    }

    public IReadOnlyList<string> GetBufferedLogs()
    {
        lock (_logLock)
        {
            return _logBuffer.ToArray();
        }
    }

    public void ClearBufferedLogs()
    {
        lock (_logLock)
        {
            _logBuffer.Clear();
        }
    }

    public static int PreferredPort()
    {
        var raw = Environment.GetEnvironmentVariable("YUKO_PORT");
        return int.TryParse(raw, out int p) && p is >= 1024 and <= 65535 ? p : 8770;
    }

    /// <summary>
    /// 校验运行环境并启动（或连接已运行的）本地 FastAPI 后端。
    /// </summary>
    public async Task StartAsync(Action<string>? onProgress = null, CancellationToken ct = default)
    {
        _root.EnsureWorkspaceDirs();
        CleanupOldLogs(keepDays: 7);

        onProgress?.Invoke("正在检查本地 Python 与前端资源…");
        if (!File.Exists(_root.VenvPython))
        {
            throw new InvalidOperationException(
                $"未找到主虚拟环境：\n{_root.VenvPython}\n\n请先按 README.md 完成 .venv 初始化后再启动。");
        }
        if (!File.Exists(_root.FrontendIndex))
        {
            throw new InvalidOperationException(
                $"未找到前端静态构建产物：\n{_root.FrontendIndex}\n\n请先运行 .\\studio.bat build 完成构建。");
        }

        onProgress?.Invoke("正在探测本地服务端口…");
        var (port, external) = await ResolvePortAsync(PreferredPort(), ct);
        Port = port;
        IsExternalInstance = external;

        if (external)
        {
            AppendLog($"[launcher] 检测到端口 {port} 上已有 YukoShionji 服务在运行，直接连接现有实例。");
            onProgress?.Invoke($"已连接运行中的工作站 (端口 {port})");
            return;
        }

        onProgress?.Invoke($"正在无黑框启动后端引擎 (127.0.0.1:{port})…");
        LaunchProcess(port);

        onProgress?.Invoke("正在等待核心引擎与数据库就绪…");
        await WaitUntilHealthyAsync(ct);
        AppendLog($"[launcher] 工作站已就绪：{BaseUrl}");
    }

    public async Task<(int Port, bool IsExternal)> ResolvePortAsync(int preferred, CancellationToken ct = default)
    {
        if (await IsYukoRunningAtAsync(preferred, ct))
        {
            return (preferred, true);
        }
        if (IsTcpPortAvailable(preferred))
        {
            return (preferred, false);
        }

        for (int candidate = preferred + 1; candidate <= Math.Min(preferred + 30, 65535); candidate++)
        {
            if (await IsYukoRunningAtAsync(candidate, ct))
            {
                return (candidate, true);
            }
            if (IsTcpPortAvailable(candidate))
            {
                AppendLog($"[launcher] 默认端口 {preferred} 已被其他程序占用，自动切换至 {candidate}。");
                return (candidate, false);
            }
        }
        throw new InvalidOperationException($"端口 {preferred}..{preferred + 30} 均已被占用，请释放端口或设置 YUKO_PORT 环境变量。");
    }

    private async Task<bool> IsYukoRunningAtAsync(int port, CancellationToken ct)
    {
        try
        {
            using var resp = await _http.GetAsync($"http://127.0.0.1:{port}/api/v1/health", ct);
            if (!resp.IsSuccessStatusCode) return false;
            using var doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync(ct));
            return doc.RootElement.TryGetProperty("app", out var appEl) && appEl.GetString() == "yukoshionji";
        }
        catch
        {
            return false;
        }
    }

    private static bool IsTcpPortAvailable(int port)
    {
        TcpListener? listener = null;
        try
        {
            listener = new TcpListener(IPAddress.Loopback, port);
            listener.Start();
            return true;
        }
        catch
        {
            return false;
        }
        finally
        {
            try { listener?.Stop(); } catch { }
        }
    }

    private void LaunchProcess(int port)
    {
        var psi = new ProcessStartInfo
        {
            FileName = _root.VenvPython,
            Arguments = $"-u -m app --port {port}",
            WorkingDirectory = _root.RootDir,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
        };
        psi.Environment["PYTHONUTF8"] = "1";
        psi.Environment["PYTHONUNBUFFERED"] = "1";
        psi.Environment["YUKO_PORT"] = port.ToString();

        var proc = new Process { StartInfo = psi, EnableRaisingEvents = true };
        proc.OutputDataReceived += (_, e) => { if (e.Data is not null) AppendLog(e.Data); };
        proc.ErrorDataReceived += (_, e) => { if (e.Data is not null) AppendLog(e.Data); };

        if (!proc.Start())
        {
            throw new InvalidOperationException("无法启动 Python 后端进程。");
        }

        _job.AddProcess(proc);
        proc.BeginOutputReadLine();
        proc.BeginErrorReadLine();
        _proc = proc;
    }

    private async Task WaitUntilHealthyAsync(CancellationToken ct)
    {
        var deadline = DateTime.UtcNow.AddSeconds(35);
        while (DateTime.UtcNow < deadline)
        {
            ct.ThrowIfCancellationRequested();
            if (_proc is { HasExited: true })
            {
                var tail = string.Join(Environment.NewLine, GetBufferedLogs().TakeLast(15));
                throw new InvalidOperationException(
                    $"后端服务意外退出（退出码 {_proc.ExitCode}）。\n\n最近日志：\n{tail}");
            }
            if (await IsYukoRunningAtAsync(Port, ct))
            {
                return;
            }
            await Task.Delay(250, ct);
        }
        throw new TimeoutException("等待后端健康检查超时（35 秒），请点击“查看日志”排查详情。");
    }

    public async Task<HealthSnapshot?> GetHealthAsync()
    {
        try
        {
            using var resp = await _http.GetAsync($"{BaseUrl}/api/v1/health");
            if (!resp.IsSuccessStatusCode) return null;
            using var doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync());
            var root = doc.RootElement;
            string ver = root.TryGetProperty("version", out var v) ? (v.GetString() ?? "3.0.0") : "3.0.0";
            int sources = 0, kept = 0;
            if (root.TryGetProperty("counts", out var c))
            {
                sources = c.TryGetProperty("sources", out var s) ? s.GetInt32() : 0;
                kept = c.TryGetProperty("kept", out var k) ? k.GetInt32() : 0;
            }
            int queued = 0, running = 0, failed = 0;
            if (root.TryGetProperty("jobs", out var jobs) && jobs.ValueKind == JsonValueKind.Object)
            {
                foreach (var prop in jobs.EnumerateObject())
                {
                    if (prop.Name.EndsWith(":queued", StringComparison.Ordinal)) queued += prop.Value.GetInt32();
                    else if (prop.Name.EndsWith(":running", StringComparison.Ordinal)) running += prop.Value.GetInt32();
                    else if (prop.Name.EndsWith(":failed", StringComparison.Ordinal)) failed += prop.Value.GetInt32();
                }
            }
            return new HealthSnapshot(ver, sources, kept, queued, running, failed);
        }
        catch
        {
            return null;
        }
    }

    public async Task<string> ReleaseVramAsync()
    {
        using var content = new StringContent("{}", Encoding.UTF8, "application/json");
        using var resp = await _http.PostAsync($"{BaseUrl}/api/v1/system/release-vram", content);
        var body = await resp.Content.ReadAsStringAsync();
        if (!resp.IsSuccessStatusCode)
        {
            throw new InvalidOperationException($"释放显存失败 ({(int)resp.StatusCode}): {body}");
        }
        try
        {
            using var doc = JsonDocument.Parse(body);
            if (doc.RootElement.TryGetProperty("message", out var m) && m.GetString() is { Length: > 0 } msg)
            {
                return msg;
            }
        }
        catch { }
        return "已请求释放空闲常驻显存。";
    }

    public async Task StopGracefullyAsync()
    {
        if (IsExternalInstance)
        {
            return;
        }
        var proc = _proc;
        if (proc is null) return;

        try
        {
            if (!proc.HasExited)
            {
                using var content = new StringContent("{}", Encoding.UTF8, "application/json");
                try
                {
                    await _http.PostAsync($"{BaseUrl}/api/v1/system/stop", content);
                }
                catch
                {
                    // 服务可能尚未完成启动或已关闭
                }

                var exited = await Task.Run(() => proc.WaitForExit(5000));
                if (!exited && !proc.HasExited)
                {
                    AppendLog("[launcher] 优雅停机超时，正在强制结束后端进程树…");
                    proc.Kill(entireProcessTree: true);
                    proc.WaitForExit(2000);
                }
            }
        }
        catch
        {
            try { if (!proc.HasExited) proc.Kill(entireProcessTree: true); } catch { }
        }
        finally
        {
            try { proc.Dispose(); } catch { }
            _proc = null;
        }
    }

    public async Task RestartAsync()
    {
        IsExternalInstance = false;
        await StopGracefullyAsync();
        await StartAsync();
    }

    private void AppendLog(string line)
    {
        var stamped = $"[{DateTime.Now:HH:mm:ss}] {line}";
        lock (_logLock)
        {
            _logBuffer.Enqueue(stamped);
            while (_logBuffer.Count > MaxBufferedLines)
            {
                _logBuffer.Dequeue();
            }
            WriteLogLineLocked(stamped);
        }
        LogReceived?.Invoke(stamped);
    }

    private void WriteLogLineLocked(string line)
    {
        try
        {
            var dateKey = DateTime.Now.ToString("yyyyMMdd");
            if (_logWriter is null || _logDateKey != dateKey)
            {
                _logWriter?.Dispose();
                Directory.CreateDirectory(_root.LogsDir);
                var logFile = Path.Combine(_root.LogsDir, $"studio-{dateKey}.log");
                _logWriter = new StreamWriter(new FileStream(logFile, FileMode.Append, FileAccess.Write, FileShare.ReadWrite), Encoding.UTF8)
                {
                    AutoFlush = true,
                };
                _logDateKey = dateKey;
            }
            _logWriter.WriteLine(line);
        }
        catch
        {
            // 日志落盘异常不影响主流程
        }
    }

    private void CleanupOldLogs(int keepDays)
    {
        try
        {
            if (!Directory.Exists(_root.LogsDir)) return;
            var cutoff = DateTime.Now.AddDays(-keepDays);
            foreach (var file in Directory.GetFiles(_root.LogsDir, "studio-*.log"))
            {
                if (File.GetLastWriteTime(file) < cutoff)
                {
                    try { File.Delete(file); } catch { }
                }
            }
        }
        catch
        {
            // 忽略清理异常
        }
    }

    public void Dispose()
    {
        lock (_logLock)
        {
            _logWriter?.Dispose();
            _logWriter = null;
        }
        _http.Dispose();
        _job.Dispose();
    }
}
