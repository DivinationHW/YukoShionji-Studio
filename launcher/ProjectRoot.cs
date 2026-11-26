using System.IO;

namespace YukoShionji.Launcher;

/// <summary>
/// 定位并管理 YukoShionji 工作站的标准目录路径。
/// </summary>
internal sealed class ProjectRoot
{
    public string RootDir { get; }

    public ProjectRoot(string rootDir)
    {
        RootDir = Path.GetFullPath(rootDir);
    }

    public string VenvPython => Path.Combine(RootDir, ".venv", "Scripts", "python.exe");
    public string FrontendIndex => Path.Combine(RootDir, "frontend", "dist", "index.html");
    public string DataDir => Path.Combine(RootDir, "data");
    public string DataSources => Path.Combine(DataDir, "sources");
    public string DataReferences => Path.Combine(DataDir, "references");
    public string DataExports => Path.Combine(DataDir, "exports");
    public string WorkspaceDir => Path.Combine(DataDir, "workspace");
    public string RunsDir => Path.Combine(RootDir, "runs");
    public string LogsDir => Path.Combine(WorkspaceDir, "logs");

    /// <summary>
    /// 从可执行文件所在目录及当前工作目录向上查找包含 app\__main__.py 的仓库根目录。
    /// </summary>
    public static ProjectRoot? Locate()
    {
        var candidates = new[]
        {
            AppContext.BaseDirectory,
            Environment.CurrentDirectory,
        };

        foreach (var start in candidates)
        {
            if (string.IsNullOrWhiteSpace(start)) continue;
            var dir = new DirectoryInfo(Path.GetFullPath(start));
            for (var depth = 0; depth < 8 && dir is not null; depth++)
            {
                var marker = Path.Combine(dir.FullName, "app", "__main__.py");
                if (File.Exists(marker))
                {
                    return new ProjectRoot(dir.FullName);
                }
                dir = dir.Parent;
            }
        }
        return null;
    }

    public void EnsureWorkspaceDirs()
    {
        Directory.CreateDirectory(WorkspaceDir);
        Directory.CreateDirectory(LogsDir);
    }
}
