using System.Diagnostics;
using System.IO;

namespace YukoShionji.Launcher;

/// <summary>
/// Windows 桌面快捷方式、默认浏览器及资源管理器打开辅助工具。
/// </summary>
internal static class ShortcutHelper
{
    public static string DesktopShortcutPath =>
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), "YukoShionji Studio.lnk");

    public static void CreateDesktopShortcut(string exePath, string workingDir)
    {
        var shellType = Type.GetTypeFromProgID("WScript.Shell")
            ?? throw new InvalidOperationException("当前系统缺少 WScript.Shell 组件，无法创建快捷方式。");
        dynamic shell = Activator.CreateInstance(shellType)!;
        try
        {
            dynamic shortcut = shell.CreateShortcut(DesktopShortcutPath);
            shortcut.TargetPath = exePath;
            shortcut.WorkingDirectory = workingDir;
            shortcut.IconLocation = $"{exePath},0";
            shortcut.Description = "YukoShionji · 本地日语角色声学数据集与试音工作站";
            shortcut.Save();
        }
        finally
        {
            System.Runtime.InteropServices.Marshal.FinalReleaseComObject(shell);
        }
    }

    public static void OpenInDefaultBrowser(string url)
    {
        Process.Start(new ProcessStartInfo
        {
            FileName = url,
            UseShellExecute = true,
        });
    }

    public static void OpenInChromeAppWindow(string url)
    {
        var chromeCandidates = new[]
        {
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "Google", "Chrome", "Application", "chrome.exe"),
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86), "Google", "Chrome", "Application", "chrome.exe"),
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Google", "Chrome", "Application", "chrome.exe"),
        };

        var chrome = chromeCandidates.FirstOrDefault(File.Exists);
        if (!string.IsNullOrEmpty(chrome) && url.StartsWith("http://127.0.0.1:", StringComparison.OrdinalIgnoreCase))
        {
            Process.Start(new ProcessStartInfo
            {
                FileName = chrome,
                Arguments = $"--app={url}",
                UseShellExecute = true,
            });
            return;
        }

        OpenInDefaultBrowser(url);
    }

    public static void OpenFolderInExplorer(string path)
    {
        if (!Directory.Exists(path) && !File.Exists(path))
        {
            throw new DirectoryNotFoundException($"目录不存在：{path}");
        }
        var target = File.Exists(path) ? Path.GetDirectoryName(path)! : path;
        Process.Start(new ProcessStartInfo
        {
            FileName = "explorer.exe",
            Arguments = $"\"{target}\"",
            UseShellExecute = true,
        });
    }
}
