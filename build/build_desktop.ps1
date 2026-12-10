$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $PSScriptRoot
$VenvPy = Join-Path $Root '.venv\Scripts\python.exe'
$BuildDir = $PSScriptRoot
$RedistDir = Join-Path $BuildDir 'redist'
$DistApp = Join-Path $Root 'dist\ReelvynARC'
$ReleaseDir = Join-Path $Root 'release'

Write-Host '=== 0. Ensuring Windows 10/11 Redistributable Prerequisites ==='
New-Item -ItemType Directory -Force -Path $RedistDir | Out-Null
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Wv2Setup = Join-Path $RedistDir 'MicrosoftEdgeWebview2Setup.exe'
if (-not (Test-Path $Wv2Setup) -or (Get-Item $Wv2Setup).Length -lt 1MB) {
    Write-Host 'Downloading Microsoft Edge WebView2 Evergreen Bootstrapper...'
    Invoke-WebRequest -Uri 'https://go.microsoft.com/fwlink/p/?LinkId=2124703' -OutFile $Wv2Setup -UseBasicParsing
}
if ((Get-Item $Wv2Setup).Length -lt 1MB) { throw 'MicrosoftEdgeWebview2Setup.exe download invalid' }

$VcRedist = Join-Path $RedistDir 'vc_redist.x64.exe'
if (-not (Test-Path $VcRedist) -or (Get-Item $VcRedist).Length -lt 15MB) {
    Write-Host 'Downloading Microsoft Visual C++ 2015-2022 x64 Redistributable...'
    Invoke-WebRequest -Uri 'https://aka.ms/vs/17/release/vc_redist.x64.exe' -OutFile $VcRedist -UseBasicParsing
}
if ((Get-Item $VcRedist).Length -lt 15MB) { throw 'vc_redist.x64.exe download invalid' }
Write-Host ("Prerequisites ready: WebView2=" + [math]::Round((Get-Item $Wv2Setup).Length/1MB, 2) + " MB, VC_Redist=" + [math]::Round((Get-Item $VcRedist).Length/1MB, 2) + " MB")

Write-Host '=== 1. Generating Reelvyn ARC multi-size Windows icon ==='
& $VenvPy (Join-Path $BuildDir 'make_icon.py')
if ($LASTEXITCODE -ne 0) { throw 'make_icon.py failed' }

Write-Host '=== 2. Cleaning prior build/dist artifacts ==='
Remove-Item -Recurse -Force (Join-Path $Root 'build\ReelvynARC') -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force $DistApp -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path $ReleaseDir | Out-Null

Write-Host '=== 3. Running PyInstaller (--onedir) ==='
Push-Location $Root
try {
    & $VenvPy -m PyInstaller --noconfirm --clean (Join-Path $BuildDir 'ReelvynARC.spec')
    if ($LASTEXITCODE -ne 0) { throw 'PyInstaller build failed' }
} finally {
    Pop-Location
}

Write-Host '=== 4. Bundling FFmpeg + FFprobe into dist\ReelvynARC\bin ==='
$BinDir = Join-Path $DistApp 'bin'
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

$FfmpegCmd = Get-Command ffmpeg -ErrorAction SilentlyContinue
$FfprobeCmd = Get-Command ffprobe -ErrorAction SilentlyContinue
$WingetBin = Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Packages\Gyan.FFmpeg.Essentials_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.0.2-essentials_build\bin'

$FfmpegSrc = if ($FfmpegCmd) { $FfmpegCmd.Source } elseif (Test-Path (Join-Path $WingetBin 'ffmpeg.exe')) { Join-Path $WingetBin 'ffmpeg.exe' } else { throw 'ffmpeg.exe not found' }
$FfprobeSrc = if ($FfprobeCmd) { $FfprobeCmd.Source } elseif (Test-Path (Join-Path $WingetBin 'ffprobe.exe')) { Join-Path $WingetBin 'ffprobe.exe' } else { throw 'ffprobe.exe not found' }

Copy-Item -Force $FfmpegSrc (Join-Path $BinDir 'ffmpeg.exe')
Copy-Item -Force $FfprobeSrc (Join-Path $BinDir 'ffprobe.exe')
Copy-Item -Force (Join-Path $BuildDir 'reelvyn.ico') (Join-Path $DistApp 'reelvyn.ico')
Write-Host ("Bundled FFmpeg: " + $FfmpegSrc)
Write-Host ("Bundled FFprobe: " + $FfprobeSrc)

Write-Host '=== 5. Building Windows Installer (.exe) via Inno Setup 6 ==='
$IsccCandidates = @(
    'C:\Program Files (x86)\Inno Setup 6\ISCC.exe',
    'C:\Program Files\Inno Setup 6\ISCC.exe',
    (Join-Path $env:LOCALAPPDATA 'Programs\Inno Setup 6\ISCC.exe')
)
$Iscc = $IsccCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Iscc) {
    $cmd = Get-Command iscc -ErrorAction SilentlyContinue
    if ($cmd) { $Iscc = $cmd.Source }
}
if (-not $Iscc) { throw 'Inno Setup 6 ISCC.exe not found' }

$InstallerExe = Join-Path $ReleaseDir 'ReelvynARC-Setup-1.1.0-win64.exe'
Remove-Item -Force (Join-Path $ReleaseDir 'ReelvynARC-Setup-*.exe') -ErrorAction SilentlyContinue
Remove-Item -Force (Join-Path $ReleaseDir 'ReelvynARC-*-Portable-win64.zip') -ErrorAction SilentlyContinue

& $Iscc (Join-Path $BuildDir 'ReelvynARC_Setup.iss')
if ($LASTEXITCODE -ne 0) { throw 'Inno Setup compilation failed' }

Write-Host '=== 5b. Refreshing Windows Shell icon cache for updated installer ==='
try {
    $ie4uinit = Join-Path $env:WINDIR 'System32\ie4uinit.exe'
    if (Test-Path $ie4uinit) {
        Start-Process -FilePath $ie4uinit -ArgumentList '-show' -WindowStyle Hidden -Wait -ErrorAction SilentlyContinue
    }
    Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class ShellRefresh {
    [DllImport("shell32.dll")]
    public static extern void SHChangeNotify(uint wEventId, uint uFlags, IntPtr dwItem1, IntPtr dwItem2);
}
"@
    $pItem = [System.Runtime.InteropServices.Marshal]::StringToHGlobalUni($InstallerExe)
    $pDir  = [System.Runtime.InteropServices.Marshal]::StringToHGlobalUni($ReleaseDir)
    try {
        [ShellRefresh]::SHChangeNotify(0x00002000, 0x0005, $pItem, [IntPtr]::Zero) # SHCNE_UPDATEITEM | SHCNF_PATHW
        [ShellRefresh]::SHChangeNotify(0x00001000, 0x0005, $pDir,  [IntPtr]::Zero) # SHCNE_UPDATEDIR  | SHCNF_PATHW
        [ShellRefresh]::SHChangeNotify(0x08000000, 0x0000, [IntPtr]::Zero, [IntPtr]::Zero) # SHCNE_ASSOCCHANGED
    } finally {
        [System.Runtime.InteropServices.Marshal]::FreeHGlobal($pItem)
        [System.Runtime.InteropServices.Marshal]::FreeHGlobal($pDir)
    }
} catch {
    Write-Host "Shell refresh notice: $_"
}

Write-Host '=== 6. Packaging Portable ZIP build ==='
$PortStage = Join-Path $ReleaseDir '_portable_stage\ReelvynARC-Portable'
$PortZip = Join-Path $ReleaseDir 'ReelvynARC-1.1.0-Portable-win64.zip'
Remove-Item -Recurse -Force (Join-Path $ReleaseDir '_portable_stage') -ErrorAction SilentlyContinue
Remove-Item -Force $PortZip -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path $PortStage | Out-Null
Copy-Item -Recurse -Force (Join-Path $DistApp '*') $PortStage
Set-Content -Path (Join-Path $PortStage 'portable.flag') -Value 'Reelvyn ARC Portable Mode' -Encoding UTF8
$PortReadme = @"
Reelvyn ARC v1.1.0 - Portable Windows x64 Build
==============================================
1. Extract the entire folder to any writable directory (avoid C:\Program Files).
2. Double-click ReelvynARC.exe to launch.
3. Because portable.flag is present beside ReelvynARC.exe:
   - Settings, cache, models, and logs store inside .\data\
   - Exported MP4/SRT Shorts save inside .\outputs\
4. Requires Microsoft Edge WebView2 Runtime (built into Windows 11).
"@
Set-Content -Path (Join-Path $PortStage 'README_PORTABLE.txt') -Value $PortReadme -Encoding UTF8

$ZipStageParent = Join-Path $ReleaseDir '_portable_stage'
& $VenvPy -c "import os, sys, zipfile; stage, out_zip = sys.argv[1], sys.argv[2]; zf = zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6); [zf.write(os.path.join(dp, fn), os.path.relpath(os.path.join(dp, fn), stage)) for dp, _, fns in os.walk(stage) for fn in fns]; zf.close(); bad = zipfile.ZipFile(out_zip, 'r').testzip(); assert bad is None, f'Bad zip entry: {bad}'" $ZipStageParent $PortZip
if ($LASTEXITCODE -ne 0) { throw 'Portable ZIP creation failed' }
Remove-Item -Recurse -Force $ZipStageParent -ErrorAction SilentlyContinue

Write-Host '=== Build Complete ==='
Get-ChildItem $ReleaseDir | Select-Object Name, @{N='SizeMB';E={[math]::Round($_.Length/1MB,2)}} | Format-Table -AutoSize
