param(
    [switch]$CreateShortcut
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$launcherDir = Join-Path $root 'launcher'
$csproj = Join-Path $launcherDir 'YukoShionji.csproj'
$icoPath = Join-Path $launcherDir 'app.ico'
$venvPy = Join-Path $root '.venv\Scripts\python.exe'
$targetExe = Join-Path $root 'YukoShionji.exe'

if (-not (Test-Path $csproj)) {
    throw "未找到启动器工程文件: $csproj"
}

$running = Get-Process -Name 'YukoShionji' -ErrorAction SilentlyContinue
if ($running) {
    throw "检测到 YukoShionji.exe 正在运行中（请先右键托盘图标选择「安全退出 YukoShionji」后再重新构建）。"
}

if (-not (Test-Path $icoPath)) {
    if (-not (Test-Path $venvPy)) {
        throw "未找到 $icoPath 且缺少 .venv Python 用于生成图标"
    }
    Write-Host "[launcher] 正在生成高清多尺寸图标..." -ForegroundColor Cyan
    & $venvPy (Join-Path $PSScriptRoot 'generate_icon.py') --output $icoPath
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$publishDir = Join-Path $env:TEMP ("yuko-launcher-pub-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Path $publishDir -Force | Out-Null

try {
    Write-Host "[launcher] 正在编译 .NET 8 托盘启动器..." -ForegroundColor Cyan
    dotnet publish $csproj `
        -c Release `
        -r win-x64 `
        --no-self-contained `
        -p:PublishSingleFile=true `
        -p:DebugType=none `
        -p:DebugSymbols=false `
        -o $publishDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $builtExe = Join-Path $publishDir 'YukoShionji.exe'
    if (-not (Test-Path $builtExe)) {
        throw "编译完成但未在输出目录找到 YukoShionji.exe"
    }

    Copy-Item -LiteralPath $builtExe -Destination $targetExe -Force
    $sizeMb = [Math]::Round((Get-Item -LiteralPath $targetExe).Length / 1MB, 2)
    Write-Host "[launcher] 已生成启动器入口: $targetExe ($sizeMb MB)" -ForegroundColor Green

    if ($CreateShortcut) {
        $desktop = [Environment]::GetFolderPath('Desktop')
        $lnkPath = Join-Path $desktop 'YukoShionji Studio.lnk'
        $shell = New-Object -ComObject WScript.Shell
        $sc = $shell.CreateShortcut($lnkPath)
        $sc.TargetPath = $targetExe
        $sc.WorkingDirectory = $root
        $sc.IconLocation = "$targetExe,0"
        $sc.Description = 'YukoShionji Studio'
        $sc.Save()
        [System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($shell) | Out-Null
        Write-Host "[launcher] 已创建桌面快捷方式: $lnkPath" -ForegroundColor Green
    }
} finally {
    Remove-Item -LiteralPath $publishDir -Recurse -Force -ErrorAction SilentlyContinue
}
