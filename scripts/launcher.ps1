# Launcher: a window before the game with the logo and one button, GIOCA, that prepares everything
# (shaders, textures, pipelines) in a window of its own and starts the game. The gear opens the
# Settings: the game folder (shaders.rpf and the game's executable) and the resolution the scene is
# drawn at (the picture always goes out at 4K, menus and text drawn at 4K by the title itself).
#   powershell -ExecutionPolicy Bypass -File launcher.ps1
# victory.exe started with no arguments (VIPort.exe, double-clicked) writes this script, logo.png, the
# font and skip-amd.txt to %LOCALAPPDATA%\victory\launcher and starts it with -Victory <itself>
# -ExeDir <its folder>: that folder is the game folder when shaders.rpf is in it, and its
# background.jpg (or .png) is used before the launcher's own.
# Looked for in the launcher's own folder: background.jpg (or .png) and logo.png for the windows (logo
# also the windows' icon), KaushanScript-Regular.ttf for the titles, victory.exe (in the repository:
# docs\logo.png, fonts\ and target\release\victory.exe). Without a picture, a sunset is drawn.
# launcher.json, next to it or in %LOCALAPPDATA%\victory, keeps the Settings (gameDir, exe,
# resolution) and may name other places (victory, cacheDir, dataDir); without a gameDir the
# launcher's folder is tried.
#
# The preparation window alone (test runs):
#   launcher.ps1 -PrepareOnly [-Victory <victory.exe>] [-Pack <shaders.rpf>] [-TitleExe <game.exe>]
#                [-Jobs <n>] [-KeepEnvironment] [-LogDir <folder>] [-CloseAfter <seconds>]
#     runs the three preparations (shader translation, texture warm, pipeline warm) in the window and
#     ends with exit code 0 when all is ready. -KeepEnvironment: the caller's VICTORY_* settings, not
#     the game's. The window closes 3 s after success; after a failure it stays open (-CloseAfter <s>:
#     closes then too, for unattended runs).
#   launcher.ps1 -Watch <progress.jsonl>
#     only shows a progress file someone else's victory --progress writes.
#   -Picture <file.png> [-PictureAfter <s>] [-Scale <n>]: the window drawn into a picture (with -Watch
#     at once, else when the preparation ends or <s> seconds after it began); -Scale 1 is 1080p, 2 is
#     4K (default: from the screen).
#   -Picture <file.png> -Screen main|hover|pressed|settings [-SettingsDir <game folder>]: the launcher's
#     first screen (GIOCA as it is, under the mouse, pressed) or the Settings, with that folder chosen.
param(
    [switch]$PrepareOnly,
    [string]$Watch,
    [string]$Victory,
    [string]$Pack,
    [string]$TitleExe,
    [int]$Jobs = 0,
    [switch]$KeepEnvironment,
    [string]$LogDir,
    [int]$CloseAfter = -1,
    [string]$Picture,
    [double]$PictureAfter = 0,
    [double]$Scale = 0,
    [ValidateSet('', 'main', 'hover', 'pressed', 'settings')][string]$Screen = '',
    [string]$SettingsDir,
    [string]$ExeDir
)
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
# Sharp at any DPI: the windows scale themselves (by the screen's height, 1080p = 1).
Add-Type -Namespace Launcher -Name Dpi -MemberDefinition '[DllImport("user32.dll")] public static extern bool SetProcessDPIAware();'
[void][Launcher.Dpi]::SetProcessDPIAware()
[System.Windows.Forms.Application]::EnableVisualStyles()

$here = $PSScriptRoot
$repo = Split-Path $here -Parent
$dataRoot = Join-Path $env:LOCALAPPDATA 'victory'
New-Item -ItemType Directory -Force $dataRoot | Out-Null
$configPath = @((Join-Path $here 'launcher.json'), (Join-Path $dataRoot 'launcher.json')) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $configPath) { $configPath = Join-Path $dataRoot 'launcher.json' }

$config = [ordered]@{ resolution = '1920x1080'; preparedFor = ''; victory = ''; gameDir = ''; exe = ''; cacheDir = ''; dataDir = '' }
if (Test-Path $configPath) {
    try { (Get-Content $configPath -Raw | ConvertFrom-Json).PSObject.Properties | ForEach-Object { $config[$_.Name] = $_.Value } } catch {}
}
function Save-Config { $config | ConvertTo-Json | Set-Content $configPath -Encoding utf8 }

# Where things are: the command line, launcher.json (the Settings), then the launcher's folder.
$victory = @($Victory, (Join-Path $here 'victory.exe'), $config.victory, (Join-Path $repo 'target\release\victory.exe')) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
function Test-GameDir([string]$dir) { [bool]($dir -and (Test-Path -LiteralPath (Join-Path $dir 'shaders.rpf'))) }
function Test-SameDir([string]$a, [string]$b) { [bool]($a -and $b -and $a.TrimEnd('\') -eq $b.TrimEnd('\')) }
# The game's executable in a folder: the biggest .exe that is not this port's (victory.exe, VIPort.exe).
function Find-GameExe([string]$dir) {
    if (-not $dir -or -not (Test-Path -LiteralPath $dir)) { return '' }
    $found = Get-ChildItem -LiteralPath $dir -Filter '*.exe' -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -notin 'victory.exe', 'VIPort.exe' -and -not ($victory -and $_.FullName -eq $victory) } |
        Sort-Object Length -Descending | Select-Object -First 1 -ExpandProperty FullName
    if ($found) { $found } else { '' }
}
# The game folder: the folder VIPort.exe is in when shaders.rpf is there, then the Settings' one.
function Resolve-Game {
    $script:gameDir = @($ExeDir, $config.gameDir, $here) | Where-Object { Test-GameDir $_ } | Select-Object -First 1
    $chosenExe = $config.exe -and (Test-Path -LiteralPath $config.exe) -and
        (-not $config.gameDir -or (Test-SameDir $script:gameDir $config.gameDir))
    $script:exe = if ($TitleExe) { $TitleExe } elseif ($chosenExe) { $config.exe } else { Find-GameExe $script:gameDir }
    $script:packFile = if ($Pack) { $Pack } elseif ($script:gameDir) { Join-Path $script:gameDir 'shaders.rpf' } else { '' }
}
Resolve-Game
$cacheDir = if ($config.cacheDir) { $config.cacheDir } else { Join-Path $dataRoot 'cache' }
$cacheDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($cacheDir)

# The settings the game is played with (README.md, "Play").
function Set-RunEnvironment {
    Get-ChildItem Env:VICTORY_* | Remove-Item
    $skip = @((Join-Path $here 'skip-amd.txt'), (Join-Path $repo 'docs\skip-amd.txt')) | Where-Object { Test-Path $_ } | Select-Object -First 1
    if ($skip) { $env:VICTORY_SKIP_PIPELINES = (Get-Content $skip -Raw).Trim() }
    $env:VICTORY_LATE_WAIT = '1'
    $env:VICTORY_WIDE_BACK = '1'
    $env:VICTORY_PIPELINE_WAIT_MS = '24'
    $env:VICTORY_RELAY_COPY_QUEUE = '0'
    $env:VICTORY_D3D12_DRED = '1'
    $env:VICTORY_SMEM_VECTOR_LOAD = '1'
    $env:VICTORY_OPT_HOST_TABLES_PURE = '1'
    $env:VICTORY_GAME_DIR = $gameDir
    $env:VICTORY_TITLE_DIR = $gameDir
    $env:VICTORY_PIPELINE_BOOK = '1'
    # kl168: the placed heap mirror 33 -> 29 ms a frame, the picture the same.
    $env:VICTORY_MIRROR_LEAN = '1'
    # kl169b: 9.4 fps against 8.3 in the same cell, the picture the same;
    # card setup 7.2 -> 2.0 ms and refresh 71 -> 48-61 ms a frame.
    $env:VICTORY_FLUSH_JOIN = '1'
    $env:VICTORY_ASK_ONCE_LEAN = '1'
    $env:VICTORY_STALE_SCAN_LEAN = '1'
    $env:VICTORY_CARD_SETUP_LEAN = '1'
    $env:VICTORY_GUARD_ANSWER_FAST = '1'
    # kl173b: 10.2 fps against 9.4 in the same cell, the picture the same,
    # no device hang since gathered refreshes register for lean card uploads.
    $env:VICTORY_REFRESH_COPY_FAST = '1'
    # kl177: holes in placeholder reservations kept until the runtime tells,
    # so clean views go by their bits: refresh 69 -> 40 ms a frame on the
    # submitting thread, guard askings 1196 -> 152, the picture the same.
    $env:VICTORY_ABSENT_ONCE = '1'
    $env:VICTORY_ABSENT_MS = 'told'
    # kl180: the title's lists on the card 58 -> 50 ms a frame (shadow mesh
    # 3.4 -> 1.2 ms), the picture the same. The shader cache is keyed by them.
    $env:VICTORY_SMEM_CBV_ROWS = '1'
    $env:VICTORY_MESH_EXCHANGE_BATCH = '1'
    $env:VICTORY_MESH_EXCHANGE_SLOTS = '1'
    # Pipelines no earlier run created are made while the world loads, not
    # at their first draw; mesh pipelines with blending on integer targets
    # are no longer refused by the host.
    $env:VICTORY_PIPELINE_ALL_EARLY = '1'
    $env:VICTORY_MESH_REFUSED_FIX = '1'
    # kl191: the stand-in ambient light reaches a typeless light texture too:
    # without it whatever the sun does not reach was black (eye sockets).
    $env:VICTORY_AMBIENT_TYPELESS = '1'
    # kl194: card copies staged through pooled uploads, no permanent twin in the
    # PC's memory: the game's peak 28.8-29.9 -> 27.5 GB, the picture the same.
    $env:VICTORY_CARD_STAGING_LEAN = '1'
    # kl122: 5.5 fps against 5.1, the picture the same; the heap-slot lock
    # waits gone (7,200 a frame, 55 ms). TABLE_STRIDES changes the translation.
    foreach ($k in 'SELECTED_HEAP_BUFFERS', 'HEAP_BUFFER_DELTA', 'TABLE_STRIDES', 'REFRESH_RANGED', 'LIGHT_REFRESH',
        'HEAP_PENDING_BUFFER_REUSE', 'HEAP_WIDE_MADE_LOCKS', 'CARD_FETCH_PAGES', 'SKIP_WC_BACK',
        'TEXTURE_POOL', 'UPLOAD_AHEAD', 'TEXTURE_NO_WC_HASH', 'CARD_ROOM_CAP',
        'TEXTURE_HASH_ONCE', 'TEXTURE_DUE_RANGE', 'TEXTURE_HASH_BEHIND', 'TEXTURE_VIEW_GUARDS', 'GUARDS_SHARED_LOOKS') { Set-Item "env:VICTORY_$k" '1' }
    # kl134: title buffers of 64 KiB and more in the card's memory (4 GB of them at most), not read by the
    # card over the bus from the PC's: the title's own card time 104-110 -> 77-88 ms a frame, 4.8 -> 6.6 fps.
    $env:VICTORY_CARD_BUFFERS_MIN_KB = '1'; $env:VICTORY_CARD_BUFFERS_MB = '4096'
    # kl136: the title's windows (vertices, indices, constants of its own allocator) in the card's memory too.
    $env:VICTORY_CARD_WINDOWS_MB = '4096'
    # kl149: no title memory in place (port 1 and windows in place off): everything the title uses is in
    # the card's memory; the one settle a frame (a copy read through another host copy) gone, the
    # card waited for 48 -> 26-31 ms a frame.
    $env:VICTORY_PORT_CONSTANTS = '0'; $env:VICTORY_INPLACE = '0'; $env:VICTORY_RELAY = '2'; $env:VICTORY_CARD_STEPS = '2'
    $env:VICTORY_NESTED_ONE_COPY = '2'
    # kl160: indirect argument clamps batched, dispatches in two parts too: 3,046 clamps and 6,092 UAV
    # barriers a frame -> 161; the title's card time 82 -> 65 ms, 9.1 fps.
    $env:VICTORY_INDIRECT_BATCH = '2'; $env:VICTORY_INDIRECT_PARTS_BATCH = '1'
    foreach ($k in 'SKIP_WC_PIECES', 'CARD_STEPS_MIRRORS', 'CARD_STEPS_WRITABLE_MIRRORS',
        'CARD_PAGE_HASH_STRIPES', 'STALE_PRECISE_RETRY', 'ABSENT_FRAME', 'PUBLISH_SHARED', 'HOLES_UNLOCKED', 'CARD_LEFT_UNCOMPARED',
        'STALE_CARD_UPLOAD', 'STALE_DIFF', 'STALE_CARD_PRIVATE_SOURCE', 'STALE_CARD_ALIASES', 'STALE_CARD_MORE_PATCHES') { Set-Item "env:VICTORY_$k" '1' }
    $env:VICTORY_CACHE_DIR = $cacheDir
    if ($config.dataDir) { $env:VICTORY_DATA_DIR = $config.dataDir }
}

# What the shader cache was prepared for: this build of victory.exe.
function Get-BuildStamp {
    if (-not $victory) { return '' }
    $f = Get-Item $victory
    "$($f.Length)-$($f.LastWriteTimeUtc.Ticks)"
}

# ---------------------------------------------------------------------------------------------------
# The look: the player's own picture (background.jpg or .png next to VIPort.exe or the launcher, never
# in the repository), else the project's default background (background-default.jpg, written next to the
# launcher by VIPort.exe; docs\background.jpg in the repository), else a drawn sunset; and the logo, dark
# translucent purple panels, sunset pink to orange.
$picturePath = foreach ($d in @($ExeDir, $here)) {
    if ($d) { foreach ($n in 'background.jpg', 'background.png') { $p = Join-Path $d $n; if (Test-Path -LiteralPath $p) { $p } } }
}
if (-not $picturePath) {
    $picturePath = foreach ($p in @((Join-Path $here 'background-default.jpg'), (Join-Path $here '..\docs\background.jpg'))) {
        if (Test-Path -LiteralPath $p) { $p }
    }
}
$picturePath = $picturePath | Select-Object -First 1
# The sunset drawn when there is no picture: the sky from deep violet through pink to orange, a low
# sun over the horizon, its glow on dark water. The titles take their fill from the sky band.
function New-Sunset([int]$w, [int]$h) {
    $bmp = New-Object System.Drawing.Bitmap($w, $h)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = 'AntiAlias'
    $horizon = [int]($h * 0.74)
    $sky = New-Object System.Drawing.Drawing2D.LinearGradientBrush((New-Object System.Drawing.Rectangle(0, 0, $w, $horizon)), [System.Drawing.Color]::Black, [System.Drawing.Color]::Black, [single]90)
    $blend = New-Object System.Drawing.Drawing2D.ColorBlend(5)
    $blend.Colors = @(
        [System.Drawing.Color]::FromArgb(22, 10, 52), [System.Drawing.Color]::FromArgb(78, 30, 122),
        [System.Drawing.Color]::FromArgb(206, 52, 136), [System.Drawing.Color]::FromArgb(255, 122, 74),
        [System.Drawing.Color]::FromArgb(255, 196, 104))
    $blend.Positions = @([single]0, [single]0.3, [single]0.6, [single]0.86, [single]1)
    $sky.InterpolationColors = $blend
    $g.FillRectangle($sky, 0, 0, $w, $horizon)
    $sky.Dispose()
    # The sun and its halo, half under the horizon.
    $r = [int]($h * 0.16); $cx = [int]($w * 0.38)
    $halo = New-Object System.Drawing.Drawing2D.GraphicsPath
    $halo.AddEllipse($cx - 3 * $r, $horizon - 3 * $r, 6 * $r, 6 * $r)
    $glow = New-Object System.Drawing.Drawing2D.PathGradientBrush($halo)
    $glow.CenterColor = [System.Drawing.Color]::FromArgb(150, 255, 214, 130)
    $glow.SurroundColors = @([System.Drawing.Color]::FromArgb(0, 255, 120, 80))
    $g.SetClip((New-Object System.Drawing.Rectangle(0, 0, $w, $horizon)))
    $g.FillPath($glow, $halo)
    $sun = New-Object System.Drawing.Drawing2D.LinearGradientBrush((New-Object System.Drawing.Rectangle(($cx - $r), ($horizon - $r), (2 * $r), (2 * $r))), [System.Drawing.Color]::FromArgb(255, 236, 150), [System.Drawing.Color]::FromArgb(255, 92, 120), [single]90)
    $g.FillEllipse($sun, $cx - $r, $horizon - $r, 2 * $r, 2 * $r)
    $g.ResetClip()
    $glow.Dispose(); $halo.Dispose(); $sun.Dispose()
    # The water: dark purple, the sun's path in stripes.
    $sea = New-Object System.Drawing.Drawing2D.LinearGradientBrush((New-Object System.Drawing.Rectangle(0, ($horizon - 1), $w, ($h - $horizon + 2))), [System.Drawing.Color]::FromArgb(96, 34, 104), [System.Drawing.Color]::FromArgb(18, 8, 38), [single]90)
    $g.FillRectangle($sea, 0, $horizon, $w, $h - $horizon)
    $sea.Dispose()
    $step = [Math]::Max(3, [int]($h * 0.012))
    for ($y = $horizon + $step; $y -lt $h; $y += $step) {
        $t = ($y - $horizon) / [double]($h - $horizon)
        $half = $r * (1.1 + 1.6 * $t)
        $a = [int](170 * (1 - $t))
        $pen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb($a, 255, 170, 110), [single][Math]::Max(1, $step * 0.35))
        $g.DrawLine($pen, [single]($cx - $half), [single]$y, [single]($cx + $half), [single]$y)
        $pen.Dispose()
    }
    $g.Dispose()
    $bmp
}
$backdrop = if ($picturePath) { [System.Drawing.Image]::FromFile($picturePath) } else { New-Sunset 1920 1080 }
$logoPath = @((Join-Path $here 'logo.png'), (Join-Path $repo 'docs\logo.png')) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
$logo = if ($logoPath) { [System.Drawing.Image]::FromFile($logoPath) } else { $null }

$scale = if ($Scale -gt 0) { $Scale } else { [Math]::Max(1.0, [System.Windows.Forms.Screen]::PrimaryScreen.Bounds.Height / 1080.0) }
function S([double]$v) { [int][Math]::Round($v * $script:scale) }

$pink = [System.Drawing.Color]::FromArgb(255, 236, 58, 140)
$violet = [System.Drawing.Color]::FromArgb(255, 92, 52, 168)
$idle = [System.Drawing.Color]::FromArgb(255, 40, 26, 72)
$white = [System.Drawing.Color]::White
$barPink = [System.Drawing.Color]::FromArgb(255, 79, 163)      # #ff4fa3
$barOrange = [System.Drawing.Color]::FromArgb(255, 179, 71)    # #ffb347
$basePurple = [System.Drawing.Color]::FromArgb(42, 20, 80)     # #2a1450
$rimPurple = [System.Drawing.Color]::FromArgb(58, 18, 80)      # #3a1250
$magenta = [System.Drawing.Color]::FromArgb(190, 30, 150)      # #be1e96
$failRed = [System.Drawing.Color]::FromArgb(255, 120, 120)
$panelColor = [System.Drawing.Color]::FromArgb(185, 25, 12, 50)

function New-Family([string[]]$names) {
    foreach ($n in $names) { try { return New-Object System.Drawing.FontFamily($n) } catch {} }
    [System.Drawing.FontFamily]::GenericSansSerif
}
# Titles in Kaushan Script (SIL Open Font License, OFL.txt), loaded from its file next to the launcher
# (in the repository: fonts\), not installed; without it, Lucida Handwriting italic.
$fontFiles = New-Object System.Drawing.Text.PrivateFontCollection
$kaushan = @((Join-Path $here 'KaushanScript-Regular.ttf'), (Join-Path $repo 'fonts\KaushanScript-Regular.ttf')) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
$scriptFamily = $null
if ($kaushan) { try { $fontFiles.AddFontFile($kaushan); $scriptFamily = $fontFiles.Families[0] } catch {} }
if (-not $scriptFamily) { $scriptFamily = New-Family 'Lucida Handwriting', 'Segoe Script' }
$scriptStyle = if ($scriptFamily.Name -ne 'Kaushan Script' -and $scriptFamily.IsStyleAvailable([System.Drawing.FontStyle]::Italic)) { [int][System.Drawing.FontStyle]::Italic } else { 0 }
$heavyFamily = New-Family 'Arial Black', 'Segoe UI Black'
$textFamily = New-Family 'Bahnschrift SemiBold', 'Segoe UI Semibold'
function New-Font($family, [double]$px, [System.Drawing.FontStyle]$style = 'Regular') {
    New-Object System.Drawing.Font($family, [single](S $px), $style, [System.Drawing.GraphicsUnit]::Pixel)
}

# The picture scaled to cover w x h, made once a size.
$backdropCache = @{}
function Get-Backdrop([int]$w, [int]$h) {
    $key = "$w x $h"
    if (-not $backdropCache.ContainsKey($key)) {
        $canvas = New-Object System.Drawing.Bitmap($w, $h)
        $g = [System.Drawing.Graphics]::FromImage($canvas)
        $g.Clear($basePurple)
        if ($backdrop) {
            $g.InterpolationMode = 'HighQualityBicubic'
            $r = [Math]::Max($w / $backdrop.Width, $h / $backdrop.Height)
            $bw = $backdrop.Width * $r; $bh = $backdrop.Height * $r
            $g.DrawImage($backdrop, [single](($w - $bw) / 2), [single](($h - $bh) / 2), [single]$bw, [single]$bh)
        }
        $g.Dispose()
        $backdropCache[$key] = $canvas
    }
    $backdropCache[$key]
}

# The logo, as tall as asked; its width.
function Draw-Logo($g, [int]$x, [int]$y, [int]$height) {
    if (-not $logo) { return 0 }
    $w = [int]($logo.Width * $height / $logo.Height)
    $g.InterpolationMode = 'HighQualityBicubic'
    $g.DrawImage($logo, $x, $y, $w, $height)
    $w
}

# Titles as the logo's script: letters filled with the sky band of the picture, a dark purple rim over
# a white outer rim. Made once (a picture a title and size).
$titleCache = @{}
function Get-Title([string]$text, [double]$px) {
    $key = "$text|$px|$scale"
    if ($titleCache.ContainsKey($key)) { return $titleCache[$key] }
    $pad = S 8
    $path = New-Object System.Drawing.Drawing2D.GraphicsPath
    $path.AddString($text, $scriptFamily, $scriptStyle, [single](S $px), (New-Object System.Drawing.Point($pad, $pad)), [System.Drawing.StringFormat]::GenericDefault)
    $r = $path.GetBounds()
    $bmp = New-Object System.Drawing.Bitmap([int]($r.Right + $pad), [int]($r.Bottom + $pad))
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = 'AntiAlias'
    $outer = New-Object System.Drawing.Pen($white, (S 11)); $outer.LineJoin = 'Round'; $g.DrawPath($outer, $path); $outer.Dispose()
    $rim = New-Object System.Drawing.Pen($rimPurple, (S 6)); $rim.LineJoin = 'Round'; $g.DrawPath($rim, $path); $rim.Dispose()
    $tile = $null
    if ($backdrop) {
        $src = New-Object System.Drawing.Rectangle([int]($backdrop.Width * 0.05), [int]($backdrop.Height * 0.50), [int]($backdrop.Width * 0.45), [int]($backdrop.Height * 0.30))
        $tile = New-Object System.Drawing.Bitmap([int][Math]::Max(1, $r.Width), [int][Math]::Max(1, $r.Height))
        $tg = [System.Drawing.Graphics]::FromImage($tile)
        $tg.DrawImage($backdrop, (New-Object System.Drawing.Rectangle(0, 0, $tile.Width, $tile.Height)), $src, [System.Drawing.GraphicsUnit]::Pixel)
        $tg.Dispose()
        $fill = New-Object System.Drawing.TextureBrush($tile)
        $fill.TranslateTransform($r.X, $r.Y)
    } else {
        $fill = New-Object System.Drawing.Drawing2D.LinearGradientBrush($r, $barPink, $barOrange, [single]90)
    }
    $g.FillPath($fill, $path)
    $fill.Dispose(); if ($tile) { $tile.Dispose() }; $path.Dispose(); $g.Dispose()
    $titleCache[$key] = @{ bitmap = $bmp; pad = $pad; width = [int]($r.Right - $pad); bounds = $r }
    $titleCache[$key]
}
function Draw-Title($g, [string]$text, [double]$px, [int]$x, [int]$y) {
    $t = Get-Title $text $px
    $g.DrawImage($t.bitmap, $x - $t.pad, $y - $t.pad, $t.bitmap.Width, $t.bitmap.Height)
    $t.width
}
# A title with the middle of its letters at (cx, cy).
function Draw-TitleCentered($g, [string]$text, [double]$px, [double]$cx, [double]$cy) {
    $t = Get-Title $text $px
    $r = $t.bounds
    $g.DrawImage($t.bitmap, [int]($cx - $r.X - $r.Width / 2), [int]($cy - $r.Y - $r.Height / 2), $t.bitmap.Width, $t.bitmap.Height)
}

# The windows' icon, from the logo: an .ico (16, 32, 48 and 256 px, PNG inside) as bytes.
function Get-LogoIconBytes {
    if (-not $logo) { return $null }
    $images = New-Object System.Collections.Generic.List[byte[]]
    $sizes = 16, 32, 48, 256
    foreach ($s in $sizes) {
        $bmp = New-Object System.Drawing.Bitmap($s, $s)
        $g = [System.Drawing.Graphics]::FromImage($bmp)
        $g.InterpolationMode = 'HighQualityBicubic'; $g.PixelOffsetMode = 'HighQuality'; $g.SmoothingMode = 'AntiAlias'
        $r = [Math]::Min($s / $logo.Width, $s / $logo.Height)
        $w = $logo.Width * $r; $h = $logo.Height * $r
        $g.DrawImage($logo, [single](($s - $w) / 2), [single](($s - $h) / 2), [single]$w, [single]$h)
        $g.Dispose()
        $ms = New-Object System.IO.MemoryStream
        $bmp.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png); $bmp.Dispose()
        $images.Add($ms.ToArray()); $ms.Dispose()
    }
    $out = New-Object System.IO.MemoryStream
    $bw = New-Object System.IO.BinaryWriter($out)
    $bw.Write([uint16]0); $bw.Write([uint16]1); $bw.Write([uint16]$sizes.Count)
    $offset = 6 + 16 * $sizes.Count
    for ($i = 0; $i -lt $sizes.Count; $i++) {
        $d = if ($sizes[$i] -ge 256) { 0 } else { $sizes[$i] }
        $bw.Write([byte]$d); $bw.Write([byte]$d); $bw.Write([byte]0); $bw.Write([byte]0)
        $bw.Write([uint16]1); $bw.Write([uint16]32); $bw.Write([uint32]$images[$i].Length); $bw.Write([uint32]$offset)
        $offset += $images[$i].Length
    }
    foreach ($b in $images) { $bw.Write($b) }
    $bw.Flush()
    , $out.ToArray()
}
$logoIconBytes = Get-LogoIconBytes
$windowIcon = $null
if ($logoIconBytes) { try { $windowIcon = New-Object System.Drawing.Icon((New-Object System.IO.MemoryStream(, $logoIconBytes))) } catch {} }
function Set-WindowLook($f, [string]$title) {
    $f.Text = $title
    if ($windowIcon) { $f.Icon = $windowIcon }
}

# Numbers as the logo's PORT: heavy white letters, a black rim, a magenta block shadow. -Right: ends
# at x. Its width.
function Draw-Heavy($g, [string]$text, [double]$px, [int]$x, [int]$y, [switch]$Right) {
    $path = New-Object System.Drawing.Drawing2D.GraphicsPath
    $path.AddString($text, $heavyFamily, [int][System.Drawing.FontStyle]::Regular, [single](S $px), (New-Object System.Drawing.Point(0, 0)), [System.Drawing.StringFormat]::GenericDefault)
    $b = $path.GetBounds()
    $m = New-Object System.Drawing.Drawing2D.Matrix
    $m.Translate($(if ($Right) { $x - $b.Right } else { $x }), $y)
    $path.Transform($m); $m.Dispose()
    $shadow = $path.Clone()
    $m = New-Object System.Drawing.Drawing2D.Matrix; $m.Translate((S 3), (S 4)); $shadow.Transform($m); $m.Dispose()
    $mb = New-Object System.Drawing.SolidBrush($magenta)
    $sp = New-Object System.Drawing.Pen($magenta, (S 7)); $sp.LineJoin = 'Round'
    $g.DrawPath($sp, $shadow); $g.FillPath($mb, $shadow)
    $black = New-Object System.Drawing.Pen([System.Drawing.Color]::Black, (S 5)); $black.LineJoin = 'Round'
    $g.DrawPath($black, $path)
    $g.FillPath([System.Drawing.Brushes]::White, $path)
    $sp.Dispose(); $mb.Dispose(); $black.Dispose(); $shadow.Dispose(); $path.Dispose()
    [int]$b.Width
}

function Draw-Bar($g, [int]$x, [int]$y, [int]$w, [int]$h, [double]$frac) {
    $back = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(140, 20, 10, 40))
    $g.FillRectangle($back, $x, $y, $w, $h); $back.Dispose()
    $fw = [int]([Math]::Max(0.0, [Math]::Min(1.0, $frac)) * $w)
    if ($fw -gt 0) {
        $grad = New-Object System.Drawing.Drawing2D.LinearGradientBrush((New-Object System.Drawing.Rectangle($x, $y, [Math]::Max($fw, 2), $h)), $barPink, $barOrange, [single]0)
        $g.FillRectangle($grad, $x, $y, $fw, $h); $grad.Dispose()
    }
    $pen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(180, 255, 255, 255), [single][Math]::Max(1, (S 1)))
    $g.DrawRectangle($pen, $x, $y, $w, $h); $pen.Dispose()
}

# A rounded pill with a white border (the launcher's buttons).
function Draw-Pill($g, $rect, [string]$text, $fill, $font) {
    $radius = [Math]::Min((S 18), [int]($rect.Height / 2))
    $path = New-Object System.Drawing.Drawing2D.GraphicsPath
    $path.AddArc($rect.X, $rect.Y, 2 * $radius, 2 * $radius, 180, 90)
    $path.AddArc($rect.Right - 2 * $radius, $rect.Y, 2 * $radius, 2 * $radius, 270, 90)
    $path.AddArc($rect.Right - 2 * $radius, $rect.Bottom - 2 * $radius, 2 * $radius, 2 * $radius, 0, 90)
    $path.AddArc($rect.X, $rect.Bottom - 2 * $radius, 2 * $radius, 2 * $radius, 90, 90)
    $path.CloseFigure()
    $brush = New-Object System.Drawing.SolidBrush($fill); $g.FillPath($brush, $path); $brush.Dispose()
    $pen = New-Object System.Drawing.Pen($white, [single](S 3)); $g.DrawPath($pen, $path); $pen.Dispose()
    $path.Dispose()
    $format = New-Object System.Drawing.StringFormat
    $format.Alignment = 'Center'; $format.LineAlignment = 'Center'
    $g.DrawString($text, $font, [System.Drawing.Brushes]::White, (New-Object System.Drawing.RectangleF($rect.X, $rect.Y, $rect.Width, $rect.Height)), $format)
    $format.Dispose()
}

function Format-Time([double]$s) {
    if ($s -lt 0 -or [double]::IsInfinity($s) -or [double]::IsNaN($s)) { return '--' }
    $t = [TimeSpan]::FromSeconds([Math]::Round($s))
    if ($t.TotalHours -ge 1) { return '{0}h {1:00}m' -f [int][Math]::Floor($t.TotalHours), $t.Minutes }
    '{0}m {1:00}s' -f $t.Minutes, $t.Seconds
}

# ---------------------------------------------------------------------------------------------------
# The preparation: victory.exe translate --cache --pipelines (shaders; then the slow ones alone),
# warm-textures, warm, each with --progress into one file the window follows (apps/victory/src/progress.rs).
$phaseTitles = [ordered]@{ shaders = 'Shader'; textures = 'Texture'; pipelines = 'Pipeline' }
$stepNames = @{
    'shaders/reading'   = 'lettura del pacchetto shader'
    'shaders/checking'  = 'controllo di cosa manca'
    'shaders/making'    = 'traduzione e compilazione'
    'shaders/slow'      = 'shader lenti, uno alla volta'
    'shaders/saving'    = 'salvataggio della libreria'
    'textures/detiling' = 'conversione delle texture in sospeso'
    'pipelines/reading' = 'lettura del libro delle pipeline'
    'pipelines/making'  = 'compilazione nel driver'
}

function New-PhaseState {
    @{ status = 'waiting'; step = ''; item = ''; done = 0; total = 0; ready = 0; already = 0; skipped = 0; refused = 0; quarantined = 0
       rate = 0.0; eta = $null; elapsedBase = 0.0; lastElapsed = 0.0; lastState = ''; error = ''; restarts = 0; note = '' }
}
$prep = @{
    phases = [ordered]@{}; progressFile = ''; logFile = ''; offset = 0; partial = ''
    runner = $false; steps = @(); stepIndex = -1; process = $null; stepStarted = $null
    result = 'running'; reason = ''; onReady = $null; closeAt = $null; form = $null
    buttons = @(); linkRect = $null; hover = ''
}
function Reset-Phases { foreach ($k in $phaseTitles.Keys) { $prep.phases[$k] = New-PhaseState } }
Reset-Phases

# New lines of the progress file.
function Read-Progress {
    $file = $prep.progressFile
    if (-not $file -or -not (Test-Path -LiteralPath $file)) { return }
    try {
        $fs = [System.IO.File]::Open($file, 'Open', 'Read', 'ReadWrite')
        try {
            if ($fs.Length -lt $prep.offset) { $prep.offset = 0; $prep.partial = '' }
            $count = [int]($fs.Length - $prep.offset)
            if ($count -le 0) { return }
            $buffer = New-Object byte[] $count
            [void]$fs.Seek($prep.offset, 'Begin')
            $count = $fs.Read($buffer, 0, $count)
            $prep.offset += $count
        } finally { $fs.Dispose() }
    } catch { return }
    $lines = ($prep.partial + [System.Text.Encoding]::UTF8.GetString($buffer, 0, $count)) -split "`n"
    $prep.partial = $lines[$lines.Count - 1]
    for ($i = 0; $i -lt $lines.Count - 1; $i++) {
        $line = $lines[$i].Trim()
        if (-not $line.StartsWith('{')) { continue }
        try { Use-ProgressLine ($line | ConvertFrom-Json) } catch {}
    }
}

function Use-ProgressLine($j) {
    $p = $prep.phases[[string]$j.phase]
    if (-not $p) { return }
    $elapsed = [double]$j.elapsed
    # A new process of the phase (the slow shaders, a retry): its time adds to the phase's.
    if ($p.lastState -in 'done', 'failed' -or $elapsed + 0.5 -lt $p.lastElapsed) { $p.elapsedBase += $p.lastElapsed }
    $p.lastElapsed = $elapsed
    $p.lastState = [string]$j.state
    $p.step = [string]$j.step; $p.item = [string]$j.item
    foreach ($k in 'done', 'total', 'ready', 'already', 'skipped', 'refused', 'quarantined') { $p[$k] = [long]$j.$k }
    $p.rate = [double]$j.rate
    $p.eta = if ($null -ne $j.eta) { [double]$j.eta } else { $null }
    if ($j.error) { $p.error = [string]$j.error }
    if (-not $prep.runner) {
        $p.status = switch ($j.state) { 'done' { 'done' } 'failed' { 'failed' } default { 'running' } }
    }
}

# A line of the launcher into the log (no byte-order mark: victory appends to it too).
function Add-Log([string]$text) { [System.IO.File]::AppendAllText($prep.logFile, "$text`r`n", (New-Object System.Text.UTF8Encoding($false))) }

function Format-Argument([string]$a) { '"' + $a + '"' }

function Stop-Step {
    if ($prep.process -and -not $prep.process.HasExited) {
        & taskkill.exe /T /F /PID $prep.process.Id 2>&1 | Out-Null
        $prep.process.WaitForExit(5000) | Out-Null
    }
    $prep.process = $null
}

function Start-Step($s) {
    $p = $prep.phases[$s.phase]
    $p.status = 'running'; $p.lastState = ''
    $argsText = ($s.args | ForEach-Object { Format-Argument $_ }) -join ' '
    Add-Log "== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') victory $argsText"
    $saved = @{}
    foreach ($k in $s.env.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $s.env[$k]) }
    try {
        # The child's output, both streams, into the log (cmd keeps victory's exit code).
        $line = '/d /s /c "' + (Format-Argument $victory) + ' ' + $argsText + ' >> ' + (Format-Argument $prep.logFile) + ' 2>&1"'
        $proc = Start-Process cmd.exe -ArgumentList $line -WindowStyle Hidden -PassThru -WorkingDirectory $dataRoot
        $null = $proc.Handle   # keeps the exit code readable
        $prep.process = $proc
        $prep.stepStarted = Get-Date
    } finally {
        foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
    }
}

function Start-NextStep {
    $prep.stepIndex++
    if ($prep.stepIndex -ge $prep.steps.Count) { Complete-Preparation; return }
    $s = $prep.steps[$prep.stepIndex]
    $s.attempt = 1
    Start-Step $s
}

# The step ended (or was stopped): the next, a retry, or the end.
function Finish-Step([int]$code, [bool]$timedOut) {
    $s = $prep.steps[$prep.stepIndex]
    $p = $prep.phases[$s.phase]
    Read-Progress
    $last = -not ($prep.steps | Select-Object -Skip ($prep.stepIndex + 1) | Where-Object { $_.phase -eq $s.phase })
    if ($code -eq 0 -and -not $timedOut) {
        if ($last) { $p.status = 'done' }
        Start-NextStep
        return
    }
    if ($s.optional) {
        $p.note = $s.optionalNote
        if ($last) { $p.status = 'done' }
        Start-NextStep
        return
    }
    # A crash (no word of failure from victory itself): the pre-build resumes and sets aside what
    # the host driver died on.
    if ($p.lastState -ne 'failed' -and $s.attempt -lt $s.tries) {
        $s.attempt++; $p.restarts++
        Start-Step $s
        return
    }
    $p.status = 'failed'
    $why = if ($p.error) { $p.error } else {
        $hex = if ($code -lt 0 -or $code -gt 255) { '0x{0:X8}' -f $code } else { "$code" }
        "victory.exe si è chiuso con il codice $hex"
    }
    Fail-Preparation "$($phaseTitles[$s.phase]): $why"
}

function Complete-Preparation {
    $prep.result = 'ready'
    Save-Picture
    if ($prep.onReady) {
        try { & $prep.onReady } catch { Fail-Preparation "Avvio del gioco non riuscito: $($_.Exception.Message)"; return }
        $prep.closeAt = (Get-Date).AddSeconds(1.5)
    } elseif ($PrepareOnly) {
        $prep.closeAt = (Get-Date).AddSeconds($(if ($CloseAfter -ge 0) { $CloseAfter } else { 3 }))
    }
}

function Fail-Preparation([string]$reason) {
    Stop-Step
    $prep.result = 'failed'; $prep.reason = $reason
    if ($prep.logFile) { try { Add-Log "== preparazione non riuscita: $reason" } catch {} }
    Save-Picture
    if ($CloseAfter -ge 0) { $prep.closeAt = (Get-Date).AddSeconds($CloseAfter) }
}

# The steps, from what is there; a failure before any step is shown in the window.
function Start-Preparation {
    Reset-Phases
    $prep.result = 'running'; $prep.reason = ''; $prep.closeAt = $null; $prep.stepIndex = -1
    if (-not $victory) { Fail-Preparation 'victory.exe non trovato (accanto al launcher, in launcher.json o con -Victory).'; return }
    if (-not $packFile -or -not (Test-Path -LiteralPath $packFile)) { Fail-Preparation "Il pacchetto degli shader (shaders.rpf) non c'è: accanto al launcher, in launcher.json o con -Pack."; return }
    $progress = @('--progress', $prep.progressFile)
    # Some pack records reference containers embedded in the title executable.
    $sources = @($packFile) + @($exe | Where-Object { $_ -and (Test-Path -LiteralPath $_) })
    $threads = if ($Jobs -gt 0) { $Jobs } else { [Environment]::ProcessorCount }
    $steps = @(@{ phase = 'shaders'; args = @('translate') + $progress + @('--cache', '--pipelines', '--jobs', "$threads") + $sources; env = @{}; tries = 4 })
    # The pipelines of the skip list take the driver minutes and much memory: made alone, once, into
    # the library; a run only loads them. Not made in time: the game runs without them, as before.
    if ($env:VICTORY_SKIP_PIPELINES) {
        $only = (($env:VICTORY_SKIP_PIPELINES -split '[\s,]+') | Where-Object { $_ }) -join ','
        $steps += @{ phase = 'shaders'; args = @('translate') + $progress + @('--cache', '--pipelines', '--jobs', '1') + $sources
            env = @{ VICTORY_MAKE_SLOW = '1'; VICTORY_TRANSLATE_ONLY = $only }; tries = 1; limit = 600; optional = $true
            optionalNote = 'shader lenti non finiti in tempo: il gioco parte senza' }
    }
    $steps += @{ phase = 'textures'; args = @('warm-textures') + $progress; env = @{}; tries = 1 }
    $steps += @{ phase = 'pipelines'; args = @('warm') + $progress; env = @{}; tries = 2 }
    $prep.steps = $steps
    Start-NextStep
}

function Update-Preparation {
    Read-Progress
    if (-not $prep.runner -or $prep.result -ne 'running' -or -not $prep.process) { return }
    $s = $prep.steps[$prep.stepIndex]
    if ($prep.process.HasExited) {
        $code = $prep.process.ExitCode
        $prep.process = $null
        Finish-Step $code $false
    } elseif ($s.limit -and ((Get-Date) - $prep.stepStarted).TotalSeconds -gt $s.limit) {
        Stop-Step
        Finish-Step -1 $true
    }
}

# What the window shows, into any graphics (the window, or a picture).
function Draw-Preparation($g, [int]$W, [int]$H) {
    $g.SmoothingMode = 'AntiAlias'; $g.TextRenderingHint = 'AntiAliasGridFit'
    $g.DrawImage((Get-Backdrop $W $H), 0, 0, $W, $H)
    $panel = New-Object System.Drawing.SolidBrush($panelColor)
    $orangeBrush = New-Object System.Drawing.SolidBrush($barOrange)
    $redBrush = New-Object System.Drawing.SolidBrush($failRed)
    $whiteBrush = [System.Drawing.Brushes]::White
    $fontStatus = New-Font $textFamily 20
    $fontText = New-Font $textFamily 18
    $fontSmall = New-Font $textFamily 16
    $fontPill = New-Font $heavyFamily 17
    $trim = New-Object System.Drawing.StringFormat
    $trim.Trimming = 'EllipsisPath'; $trim.FormatFlags = 'NoWrap'
    $wrap = New-Object System.Drawing.StringFormat
    $wrap.Trimming = 'EllipsisWord'
    $px = S 30; $pw = $W - 2 * $px

    # Head: the logo, the title, what is going on.
    $headH = S 150
    $g.FillRectangle($panel, $px, (S 16), $pw, $headH)
    $tx = $px + (S 20)
    $lw = Draw-Logo $g ($px + (S 12)) (S 22) (S 138)
    if ($lw) { $tx = $px + (S 12) + $lw + (S 22) }
    [void](Draw-Title $g 'Preparazione' 54 $tx (S 30))
    $sep = '   ' + [char]0x00B7 + '   '
    $message = switch ($prep.result) {
        'running' { if ($prep.runner) { "Controllo di shader, texture e pipeline: quello che è già pronto si salta" } else { 'Segue ' + [System.IO.Path]::GetFileName($prep.progressFile) } }
        'ready' { if ($prep.onReady) { "Tutto pronto: avvio del gioco..." } else { 'Tutto pronto.' } }
        'failed' { 'Preparazione non riuscita: ' + $prep.reason }
        'cancelled' { "Preparazione interrotta: la prossima volta riprende da dove era rimasta." }
    }
    $messageBrush = if ($prep.result -eq 'failed') { $redBrush } else { $orangeBrush }
    $g.DrawString($message, $fontStatus, $messageBrush, (New-Object System.Drawing.RectangleF(($tx + (S 4)), (S 108), ($px + $pw - $tx - (S 20)), (S 56))), $wrap)

    # A panel a phase.
    $y = S 182
    foreach ($name in $phaseTitles.Keys) {
        $p = $prep.phases[$name]
        $ph = S 178
        $g.FillRectangle($panel, $px, $y, $pw, $ph)
        [void](Draw-Title $g $phaseTitles[$name] 38 ($px + (S 22)) ($y + (S 4)))
        $step = $stepNames["$name/$($p.step)"]
        $status = switch ($p.status) {
            'waiting' { 'in attesa' }
            'running' { 'in corso' + $(if ($step) { ": $step" } else { '' }) }
            'done' {
                if ($name -eq 'textures' -and $p.total -eq 0) { "fatto: nessuna texture in sospeso" }
                elseif ($p.total -gt 0 -and $p.ready -eq 0 -and $p.done -ge $p.total) { "fatto: era già tutto pronto" }
                else { 'fatto' }
            }
            'failed' { 'non riuscito' + $(if ($p.error) { ': ' + $p.error } else { '' }) }
        }
        $sx = $px + (S 250)
        $statusBrush = if ($p.status -eq 'failed') { $redBrush } else { $orangeBrush }
        $sw = [int]$g.MeasureString($status, $fontStatus).Width
        $g.DrawString($status, $fontStatus, $statusBrush, (New-Object System.Drawing.RectangleF($sx, ($y + (S 18)), ($px + $pw - $sx - (S 20)), (S 30))), $trim)
        if ($p.status -eq 'running' -and $p.item) {
            $ix = $sx + $sw + (S 14)
            $iw = $px + $pw - $ix - (S 20)
            if ($iw -gt (S 60)) { $g.DrawString($p.item, $fontSmall, $whiteBrush, (New-Object System.Drawing.RectangleF($ix, ($y + (S 21)), $iw, (S 26))), $trim) }
        }
        $frac = if ($p.total -gt 0) { [Math]::Min(1.0, $p.done / $p.total) } elseif ($p.status -eq 'done') { 1.0 } else { 0.0 }
        if ($p.status -eq 'done') { $frac = 1.0 }
        Draw-Bar $g ($px + (S 20)) ($y + (S 58)) ($pw - (S 40)) (S 30) $frac
        if ($p.status -ne 'waiting') {
            $nx = $px + (S 20)
            if ($p.total -gt 0) { $nx += Draw-Heavy $g ('{0:N0} / {1:N0}' -f $p.done, $p.total) 22 $nx ($y + (S 99)) }
            [void](Draw-Heavy $g ('{0:N1}%' -f (100 * $frac)) 28 ($px + $pw - (S 24)) ($y + (S 95)) -Right)
            $elapsed = $p.elapsedBase + $p.lastElapsed
            $info = 'trascorso ' + (Format-Time $elapsed)
            if ($p.status -eq 'running' -and $p.total -gt 0) {
                $rate = if ($p.rate -ge 10) { '{0:N0}' -f $p.rate } else { '{0:N1}' -f $p.rate }
                $eta = if ($null -ne $p.eta) { Format-Time $p.eta } else { '--' }
                $info += $sep + "mancano $eta" + $sep + "$rate al secondo"
            }
            $g.DrawString($info, $fontText, $whiteBrush, ($nx + (S 30)), ($y + (S 103)))
            # What was made and what went wrong, as counts.
            $made = if ($name -eq 'textures') { "convertite: {0:N0}$($sep)già pronte: {1:N0}" -f $p.ready, $p.already } else { "fatte ora: {0:N0}$($sep)già pronte: {1:N0}" -f $p.ready, $p.already }
            $problems = if ($name -eq 'textures') { 'non convertite: {0:N0}' -f $p.refused } else {
                "crash del driver (messi da parte): {0:N0}$($sep)rifiutati: {1:N0}$($sep)saltati: {2:N0}" -f $p.quarantined, $p.refused, $p.skipped
            }
            if ($p.restarts) { $problems += "$($sep)ripartenze: $($p.restarts)" }
            if ($p.note) { $problems += "$sep$($p.note)" }
            $mw = [int]$g.MeasureString($made + $sep, $fontSmall).Width
            $g.DrawString($made + $sep, $fontSmall, $whiteBrush, ($px + (S 20)), ($y + (S 142)))
            $g.DrawString($problems, $fontSmall, $orangeBrush, (New-Object System.Drawing.RectangleF(($px + (S 20) + $mw), ($y + (S 142)), ($pw - (S 40) - $mw), (S 26))), $trim)
        }
        $y += $ph + (S 12)
    }

    # Foot: the log (a click opens it) and the buttons.
    $fh = S 80
    $g.FillRectangle($panel, $px, $y, $pw, $fh)
    $buttons = @()
    if ($prep.result -eq 'running' -and $prep.runner) { $buttons += @{ id = 'cancel'; text = 'ANNULLA' } }
    if ($prep.result -in 'failed', 'cancelled' -and $prep.runner) { $buttons += @{ id = 'retry'; text = 'RIPROVA' } }
    if ($prep.result -ne 'running' -or -not $prep.runner) { $buttons += @{ id = 'close'; text = 'CHIUDI' } }
    $bx = $px + $pw - (S 20)
    foreach ($b in $buttons) {
        $bw = S 190
        $bx -= $bw
        $b.rect = New-Object System.Drawing.Rectangle($bx, ($y + (S 13)), $bw, (S 54))
        $fill = if ($b.id -eq 'retry') { $pink } else { $idle }
        if ($prep.hover -eq $b.id) { $fill = [System.Windows.Forms.ControlPaint]::Light($fill, 0.3) }
        Draw-Pill $g $b.rect $b.text $fill $fontPill
        $bx -= S 16
    }
    $prep.buttons = $buttons
    $logShown = if ($prep.logFile) { $prep.logFile } else { $prep.progressFile }
    if ($logShown) {
        $lx = $px + (S 20); $lwidth = $bx - $lx - (S 10)
        $g.DrawString('Registro (clic per aprirlo):', $fontSmall, $orangeBrush, $lx, ($y + (S 12)))
        $linkFont = New-Font $textFamily 16 'Underline'
        $linkBrush = if ($prep.hover -eq 'log') { $orangeBrush } else { $whiteBrush }
        $rect = New-Object System.Drawing.RectangleF($lx, ($y + (S 40)), $lwidth, (S 28))
        $g.DrawString($logShown, $linkFont, $linkBrush, $rect, $trim)
        $lsize = $g.MeasureString($logShown, $linkFont)
        $prep.linkRect = New-Object System.Drawing.Rectangle([int]$lx, [int]($y + (S 40)), [int][Math]::Min($lsize.Width, $lwidth), [int]$lsize.Height)
        $prep.linkTarget = $logShown
        $linkFont.Dispose()
    }
    foreach ($o in $panel, $orangeBrush, $redBrush, $fontStatus, $fontText, $fontSmall, $fontPill, $trim, $wrap) { $o.Dispose() }
}

function Get-PreparationSize { New-Object System.Drawing.Size((S 1150), (S 872)) }

# -Picture: the window as it is now, into a PNG.
function Save-Picture([switch]$Now) {
    if (-not $Picture -or ($PictureAfter -gt 0 -and -not $Now)) { return }
    $size = Get-PreparationSize
    $bmp = New-Object System.Drawing.Bitmap($size.Width, $size.Height)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    Draw-Preparation $g $size.Width $size.Height
    $g.Dispose()
    $bmp.Save($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Picture), [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
}

function Get-HitTarget([System.Drawing.Point]$pt) {
    foreach ($b in $prep.buttons) { if ($b.rect -and $b.rect.Contains($pt)) { return $b.id } }
    if ($prep.linkRect -and $prep.linkRect.Contains($pt)) { return 'log' }
    ''
}

# The preparation window: runs the preparation (-Runner) or follows a progress file. True when ready.
function Show-Preparation($owner, [switch]$Runner, $OnReady) {
    $prep.runner = [bool]$Runner
    $prep.onReady = $OnReady
    if ($Runner) {
        $logs = if ($LogDir) { $LogDir } else { Join-Path $dataRoot 'logs' }
        New-Item -ItemType Directory -Force $logs | Out-Null
        $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
        $prep.logFile = Join-Path $logs "preparazione-$stamp.log"
        $prep.progressFile = Join-Path $logs "preparazione-$stamp.progress.jsonl"
        $prep.offset = 0; $prep.partial = ''
    }
    $f = New-Object System.Windows.Forms.Form
    Set-WindowLook $f 'VI Port - Preparazione'
    $f.ClientSize = Get-PreparationSize
    $f.FormBorderStyle = 'FixedSingle'
    $f.MaximizeBox = $false
    $f.StartPosition = 'CenterScreen'
    $f.BackColor = $basePurple
    $f.ShowInTaskbar = -not $owner
    $f.GetType().GetProperty('DoubleBuffered', [System.Reflection.BindingFlags]'NonPublic,Instance').SetValue($f, $true, $null)
    $prep.form = $f
    $f.Add_Paint({ param($s, $e) Draw-Preparation $e.Graphics $s.ClientSize.Width $s.ClientSize.Height })
    $f.Add_MouseMove({
        param($s, $e)
        $hit = Get-HitTarget $e.Location
        $s.Cursor = if ($hit) { [System.Windows.Forms.Cursors]::Hand } else { [System.Windows.Forms.Cursors]::Default }
        if ($hit -ne $prep.hover) { $prep.hover = $hit; $s.Invalidate() }
    })
    $f.Add_MouseClick({
        param($s, $e)
        switch (Get-HitTarget $e.Location) {
            'log' { if (Test-Path -LiteralPath $prep.linkTarget) { Start-Process notepad.exe -ArgumentList (Format-Argument $prep.linkTarget) } }
            'cancel' { Stop-Step; $prep.result = 'cancelled' }
            'retry' { Start-Preparation }
            'close' { $s.Close() }
        }
        $s.Invalidate()
    })
    $timer = New-Object System.Windows.Forms.Timer
    $timer.Interval = 500
    $timer.Add_Tick({
        try { Update-Preparation } catch { Fail-Preparation $_.Exception.Message }
        if ($PictureAfter -gt 0 -and -not $prep.pictureTaken -and ((Get-Date) - $prep.shownAt).TotalSeconds -ge $PictureAfter) { Save-Picture -Now; $prep.pictureTaken = $true }
        if ($prep.closeAt -and (Get-Date) -ge $prep.closeAt) { $prep.form.Close() }
        $prep.form.Invalidate()
    })
    # In front even when a console started it (test runs), then an ordinary window.
    $f.Add_Shown({ $prep.shownAt = Get-Date; $prep.form.TopMost = $true; $prep.form.Activate(); $prep.form.TopMost = $false; if ($prep.runner) { Start-Preparation }; $timer.Start() })
    # Closed while running: the step stops (everything is resumable).
    $f.Add_FormClosing({ $timer.Stop(); if ($prep.result -eq 'running' -and $prep.runner) { Stop-Step; $prep.result = 'cancelled' } })
    if ($owner) { [void]$f.ShowDialog($owner) } else { [void]$f.ShowDialog() }
    $timer.Dispose(); $f.Dispose()
    $prep.result -eq 'ready'
}

# ---------------------------------------------------------------------------------------------------
if ($Watch) {
    $prep.progressFile = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Watch)
    if ($Picture) { Read-Progress; Save-Picture -Now; exit 0 }
    [void](Show-Preparation $null)
    exit 0
}
if ($PrepareOnly) {
    if (-not $KeepEnvironment) { Set-RunEnvironment }
    $ready = Show-Preparation $null -Runner
    exit $(if ($ready) { 0 } else { 1 })
}

# ---------------------------------------------------------------------------------------------------
# The launcher window: the player's picture, the logo where the picture is free (top right, over the
# sky), the GIOCA plate and a gear for the Settings, all drawn by hand.
function New-RoundPath([double]$x, [double]$y, [double]$w, [double]$h, [double]$radius) {
    $d = 2 * $radius
    $p = New-Object System.Drawing.Drawing2D.GraphicsPath
    $p.AddArc([single]$x, [single]$y, [single]$d, [single]$d, 180, 90)
    $p.AddArc([single]($x + $w - $d), [single]$y, [single]$d, [single]$d, 270, 90)
    $p.AddArc([single]($x + $w - $d), [single]($y + $h - $d), [single]$d, [single]$d, 0, 90)
    $p.AddArc([single]$x, [single]($y + $h - $d), [single]$d, [single]$d, 90, 90)
    $p.CloseFigure()
    $p
}

$mainSize = New-Object System.Drawing.Size((S 1280), (S 720))
$ui = @{
    hover = ''; pressed = ''; canvas = $null; busy = $false
    rects = @{
        play = New-Object System.Drawing.Rectangle((S 80), (S 578), (S 384), (S 108))
        gear = New-Object System.Drawing.Rectangle((S 18), (S 18), (S 54), (S 54))
    }
}

# The picture with the logo on it, made once.
function Get-MainCanvas([int]$W, [int]$H) {
    if (-not $ui.canvas -or $ui.canvas.Width -ne $W -or $ui.canvas.Height -ne $H) {
        $c = (Get-Backdrop $W $H).Clone()
        $g = [System.Drawing.Graphics]::FromImage($c)
        $lh = S 200
        $lw = if ($logo) { [int]($logo.Width * $lh / $logo.Height) } else { 0 }
        [void](Draw-Logo $g ($W - $lw - (S 14)) (S 12) $lh)
        $g.Dispose()
        $ui.canvas = $c
    }
    $ui.canvas
}

# The state of a drawn button: '', 'hover' or 'pressed'.
function Get-ButtonState($state, [string]$id) {
    if ($state.hover -ne $id) { return '' }
    if ($state.pressed -eq $id) { return 'pressed' }
    'hover'
}

# GIOCA as the logo's PORT block: a dark purple plate, white rim with a black edge, magenta block
# shadow; the word in the logo's script filled with the sunset. Under the mouse the plate lights up
# with a pink glow; pressed, it goes down onto its shadow.
function Draw-PlayPlate($g, $rect, [string]$state) {
    $radius = S 30
    $shadow = New-RoundPath ($rect.X + (S 7)) ($rect.Y + (S 8)) $rect.Width $rect.Height $radius
    $mb = New-Object System.Drawing.SolidBrush($magenta); $g.FillPath($mb, $shadow); $mb.Dispose()
    $edge = New-Object System.Drawing.Pen([System.Drawing.Color]::Black, (S 3)); $g.DrawPath($edge, $shadow); $edge.Dispose()
    $shadow.Dispose()
    $down = if ($state -eq 'pressed') { S 5 } else { 0 }
    $x = $rect.X + $down; $y = $rect.Y + $down
    $plate = New-RoundPath $x $y $rect.Width $rect.Height $radius
    if ($state -eq 'hover') {
        foreach ($w in 40, 30, 21) {
            $glow = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(85, 255, 79, 163), (S $w)); $glow.LineJoin = 'Round'
            $g.DrawPath($glow, $plate); $glow.Dispose()
        }
    }
    $fill = switch ($state) {
        'hover' { [System.Drawing.Color]::FromArgb(250, 128, 36, 150) }
        'pressed' { [System.Drawing.Color]::FromArgb(250, 30, 10, 58) }
        default { [System.Drawing.Color]::FromArgb(245, 42, 20, 80) }
    }
    $brush = New-Object System.Drawing.SolidBrush($fill); $g.FillPath($brush, $plate); $brush.Dispose()
    # A sheen on the upper half.
    $top = New-Object System.Drawing.RectangleF($x, $y, $rect.Width, ($rect.Height / 2))
    $sheen = New-Object System.Drawing.Drawing2D.LinearGradientBrush($top, [System.Drawing.Color]::FromArgb(50, 255, 255, 255), [System.Drawing.Color]::FromArgb(0, 255, 255, 255), [single]90)
    $clip = $g.Clip; $g.SetClip($plate); $g.FillRectangle($sheen, $top); $g.Clip = $clip; $sheen.Dispose()
    $black = New-Object System.Drawing.Pen([System.Drawing.Color]::Black, (S 9)); $black.LineJoin = 'Round'; $g.DrawPath($black, $plate); $black.Dispose()
    $rim = New-Object System.Drawing.Pen($white, (S 5)); $rim.LineJoin = 'Round'; $g.DrawPath($rim, $plate); $rim.Dispose()
    $plate.Dispose()
    Draw-TitleCentered $g 'Gioca' 78 ($x + $rect.Width / 2) ($y + $rect.Height / 2)
}

# The gear for the Settings: a white gear on a small dark purple disc with a white rim.
function Draw-Gear($g, $rect, [string]$state) {
    $down = if ($state -eq 'pressed') { S 2 } else { 0 }
    $x = $rect.X + $down; $y = $rect.Y + $down; $d = $rect.Width
    $disc = switch ($state) { 'hover' { $pink } 'pressed' { [System.Windows.Forms.ControlPaint]::Dark($pink, 0.1) } default { [System.Drawing.Color]::FromArgb(225, 42, 20, 80) } }
    $brush = New-Object System.Drawing.SolidBrush($disc); $g.FillEllipse($brush, $x, $y, $d, $d); $brush.Dispose()
    $black = New-Object System.Drawing.Pen([System.Drawing.Color]::Black, (S 5)); $g.DrawEllipse($black, $x, $y, $d, $d); $black.Dispose()
    $rim = New-Object System.Drawing.Pen($white, (S 2.5)); $g.DrawEllipse($rim, $x, $y, $d, $d); $rim.Dispose()
    $cx = $x + $d / 2; $cy = $y + $d / 2
    $n = 8; $period = 2 * [Math]::PI / $n
    $outer = $d * 0.36; $inner = $d * 0.26
    $points = New-Object 'System.Drawing.PointF[]' (4 * $n)
    for ($k = 0; $k -lt $n; $k++) {
        $c = $k * $period
        $i = 0
        foreach ($pair in @(@($inner, -0.30), @($outer, -0.16), @($outer, 0.16), @($inner, 0.30))) {
            $a = $c + $pair[1] * $period
            $points[4 * $k + $i] = New-Object System.Drawing.PointF([single]($cx + $pair[0] * [Math]::Cos($a)), [single]($cy + $pair[0] * [Math]::Sin($a)))
            $i++
        }
    }
    $path = New-Object System.Drawing.Drawing2D.GraphicsPath
    $path.AddPolygon($points)
    $hole = $d * 0.11
    $path.AddEllipse([single]($cx - $hole), [single]($cy - $hole), [single](2 * $hole), [single](2 * $hole))
    $g.FillPath([System.Drawing.Brushes]::White, $path)
    $path.Dispose()
}

function Draw-Main($g, [int]$W, [int]$H) {
    $g.SmoothingMode = 'AntiAlias'; $g.InterpolationMode = 'HighQualityBicubic'
    $g.DrawImage((Get-MainCanvas $W $H), 0, 0, $W, $H)
    Draw-PlayPlate $g $ui.rects.play (Get-ButtonState $ui 'play')
    Draw-Gear $g $ui.rects.gear (Get-ButtonState $ui 'gear')
}

# ---------------------------------------------------------------------------------------------------
# Settings: the game folder (and its executable), the resolution, a desktop shortcut. SALVA keeps them
# in launcher.json (gameDir, exe, resolution), used at every start.
$resolutions = [ordered]@{ '3840x2160' = '4K'; '2560x1440' = '1440p'; '1920x1080' = 'FULL HD' }
$set = @{ dir = ''; exe = ''; exeHow = ''; res = ''; hover = ''; pressed = ''; rects = @{}; note = ''; noteBad = $false; form = $null; saved = $false }

# A folder chosen: its shaders.rpf and the executable in it.
function Set-SettingsGame([string]$dir) {
    $set.dir = $dir
    $set.exe = Find-GameExe $dir
    $set.exeHow = if ($set.exe) { 'found' } else { 'missing' }
}

function Reset-Settings {
    $set.res = if ($resolutions.Contains([string]$config.resolution)) { [string]$config.resolution } else { '1920x1080' }
    $dir = if ($gameDir) { $gameDir } else { [string]$config.gameDir }
    Set-SettingsGame $dir
    if ($exe -and (Test-Path -LiteralPath $exe)) {
        $set.exe = $exe
        $set.exeHow = if ($dir -and (Split-Path $exe -Parent).TrimEnd('\') -eq $dir.TrimEnd('\')) { 'found' } else { 'chosen' }
    }
    $set.note = ''; $set.noteBad = $false; $set.hover = ''; $set.pressed = ''; $set.saved = $false
}

function Select-GameFolder {
    $d = New-Object System.Windows.Forms.FolderBrowserDialog
    $d.Description = "La cartella del gioco: quella con shaders.rpf e l'eseguibile del gioco."
    $d.ShowNewFolderButton = $false
    if ($set.dir -and (Test-Path -LiteralPath $set.dir)) { $d.SelectedPath = $set.dir }
    $ok = $d.ShowDialog($set.form) -eq 'OK'
    $path = $d.SelectedPath
    $d.Dispose()
    if (-not $ok -or -not $path) { return }
    Set-SettingsGame $path
    $set.note = ''
    $set.form.Refresh()
    # No executable in it: a second picker asks for it.
    if (-not $set.exe) { Select-GameExe }
}

function Select-GameExe {
    $d = New-Object System.Windows.Forms.OpenFileDialog
    $d.Title = "L'eseguibile del gioco (quello accanto a shaders.rpf)"
    $d.Filter = 'Eseguibile (*.exe)|*.exe'
    if ($set.dir -and (Test-Path -LiteralPath $set.dir)) { $d.InitialDirectory = $set.dir }
    if ($d.ShowDialog($set.form) -eq 'OK') { $set.exe = $d.FileName; $set.exeHow = 'chosen' }
    $d.Dispose()
}

function Save-Settings {
    $config.gameDir = $set.dir
    $config.exe = $set.exe
    $config.resolution = $set.res
    Save-Config
    Resolve-Game
}

# "VI Port" on the desktop: VIPort.exe (with its own icon) when the launcher came from it, else this
# launcher with logo.ico (made from logo.png, next to the launcher).
function New-DesktopShortcut {
    $link = Join-Path ([Environment]::GetFolderPath('Desktop')) 'VI Port.lnk'
    $shell = New-Object -ComObject WScript.Shell
    $s = $shell.CreateShortcut($link)
    $s.Description = 'VI Port'
    if ($ExeDir -and $victory) {
        $s.TargetPath = $victory
        $s.WorkingDirectory = $ExeDir
        $s.IconLocation = "$victory,0"
    } else {
        $s.TargetPath = Join-Path $PSHOME 'powershell.exe'
        $s.Arguments = '-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "' + $PSCommandPath + '"'
        $s.WorkingDirectory = $here
    }
    if (-not $ExeDir -and $logoIconBytes) {
        $ico = Join-Path $here 'logo.ico'
        [System.IO.File]::WriteAllBytes($ico, $logoIconBytes)
        $s.IconLocation = "$ico,0"
    }
    $s.Save()
    [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($shell)
}

function Invoke-SettingsAction([string]$id) {
    switch -Regex ($id) {
        '^folder$' { Select-GameFolder }
        '^exe$' { Select-GameExe }
        '^res:(.+)$' { $set.res = $Matches[1] }
        '^link$' {
            try { New-DesktopShortcut; $set.note = 'Collegamento "VI Port" creato sul desktop.'; $set.noteBad = $false }
            catch { $set.note = "Collegamento non creato: $($_.Exception.Message)"; $set.noteBad = $true }
        }
        '^save$' { Save-Settings; $set.saved = $true; $set.form.Close() }
        '^cancel$' { $set.form.Close() }
    }
}

# A tick or a cross in a disc: what was found and what was not.
function Draw-Badge($g, [double]$x, [double]$y, [bool]$ok) {
    $d = S 28
    $fill = if ($ok) { $barOrange } else { $failRed }
    $brush = New-Object System.Drawing.SolidBrush($fill); $g.FillEllipse($brush, [single]$x, [single]$y, $d, $d); $brush.Dispose()
    $rim = New-Object System.Drawing.Pen($white, (S 2)); $g.DrawEllipse($rim, [single]$x, [single]$y, $d, $d); $rim.Dispose()
    $pen = New-Object System.Drawing.Pen($basePurple, (S 3.5)); $pen.StartCap = 'Round'; $pen.EndCap = 'Round'; $pen.LineJoin = 'Round'
    if ($ok) {
        $g.DrawLines($pen, [System.Drawing.PointF[]]@(
            (New-Object System.Drawing.PointF([single]($x + 0.27 * $d), [single]($y + 0.52 * $d))),
            (New-Object System.Drawing.PointF([single]($x + 0.44 * $d), [single]($y + 0.70 * $d))),
            (New-Object System.Drawing.PointF([single]($x + 0.74 * $d), [single]($y + 0.32 * $d)))))
    } else {
        $g.DrawLine($pen, [single]($x + 0.32 * $d), [single]($y + 0.32 * $d), [single]($x + 0.68 * $d), [single]($y + 0.68 * $d))
        $g.DrawLine($pen, [single]($x + 0.68 * $d), [single]($y + 0.32 * $d), [single]($x + 0.32 * $d), [single]($y + 0.68 * $d))
    }
    $pen.Dispose()
}

function Draw-SettingsButton($g, [string]$id, $rect, [string]$text, $fill, $font) {
    $set.rects[$id] = $rect
    switch (Get-ButtonState $set $id) {
        'hover' { $fill = [System.Windows.Forms.ControlPaint]::Light($fill, 0.3) }
        'pressed' {
            $fill = [System.Windows.Forms.ControlPaint]::Dark($fill, 0.05)
            $rect = New-Object System.Drawing.Rectangle(($rect.X + (S 2)), ($rect.Y + (S 2)), $rect.Width, $rect.Height)
        }
    }
    Draw-Pill $g $rect $text $fill $font
}

function Get-SettingsSize { New-Object System.Drawing.Size((S 1000), (S 718)) }

function Draw-Settings($g, [int]$W, [int]$H) {
    $g.SmoothingMode = 'AntiAlias'; $g.TextRenderingHint = 'AntiAliasGridFit'; $g.InterpolationMode = 'HighQualityBicubic'
    $g.DrawImage((Get-Backdrop $W $H), 0, 0, $W, $H)
    # A veil over the picture: the Settings read clearly over the title art.
    $veil = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(120, 20, 8, 40)); $g.FillRectangle($veil, 0, 0, $W, $H); $veil.Dispose()
    $panel = New-Object System.Drawing.SolidBrush($panelColor)
    $orangeBrush = New-Object System.Drawing.SolidBrush($barOrange)
    $redBrush = New-Object System.Drawing.SolidBrush($failRed)
    $greyBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(200, 210, 200, 225))
    $whiteBrush = [System.Drawing.Brushes]::White
    $fontText = New-Font $textFamily 20
    $fontSmall = New-Font $textFamily 17
    $fontPill = New-Font $heavyFamily 16
    $trim = New-Object System.Drawing.StringFormat
    $trim.Trimming = 'EllipsisPath'; $trim.FormatFlags = 'NoWrap'; $trim.LineAlignment = 'Center'
    $wrap = New-Object System.Drawing.StringFormat
    $wrap.LineAlignment = 'Center'
    $set.rects = @{}
    $px = S 30; $pw = $W - 2 * $px

    # Head: the title and a word on what to do.
    [void](Draw-Title $g 'Impostazioni' 56 ($px + (S 8)) (S 18))
    if ($set.note) {
        $nb = if ($set.noteBad) { $redBrush } else { $orangeBrush }
        $nw = [int]$g.MeasureString($set.note, $fontText).Width + (S 30)
        $g.FillRectangle($panel, ($W - $px - $nw), (S 40), $nw, (S 44))
        $g.DrawString($set.note, $fontText, $nb, (New-Object System.Drawing.RectangleF(($W - $px - $nw + (S 15)), (S 40), $nw, (S 44))), $wrap)
    }

    # The game folder: the path, shaders.rpf, the executable.
    $y = S 122
    $g.FillRectangle($panel, $px, $y, $pw, (S 290))
    [void](Draw-Title $g 'Cartella del gioco' 36 ($px + (S 22)) ($y + (S 6)))
    $bw = S 250
    $bx = $px + $pw - (S 24) - $bw
    $box = New-Object System.Drawing.Rectangle(($px + (S 24)), ($y + (S 72)), ($bx - $px - (S 40)), (S 52))
    $boxPath = New-RoundPath $box.X $box.Y $box.Width $box.Height (S 10)
    $boxBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(210, 14, 6, 30)); $g.FillPath($boxBrush, $boxPath); $boxBrush.Dispose()
    $boxPen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(200, 255, 255, 255), (S 2)); $g.DrawPath($boxPen, $boxPath); $boxPen.Dispose(); $boxPath.Dispose()
    $textRect = New-Object System.Drawing.RectangleF(($box.X + (S 14)), $box.Y, ($box.Width - (S 28)), $box.Height)
    if ($set.dir) { $g.DrawString($set.dir, $fontText, $whiteBrush, $textRect, $trim) }
    else { $g.DrawString('nessuna cartella scelta', $fontText, $greyBrush, $textRect, $trim) }
    $folderFill = if ($set.dir) { $idle } else { $pink }
    Draw-SettingsButton $g 'folder' (New-Object System.Drawing.Rectangle($bx, ($y + (S 72)), $bw, (S 52))) 'SCEGLI CARTELLA' $folderFill $fontPill

    $rpf = Test-GameDir $set.dir
    $ry = $y + (S 146)
    Draw-Badge $g ($px + (S 26)) ($ry + (S 4)) $rpf
    $rpfText = if (-not $set.dir) { 'shaders.rpf: scegli prima la cartella' } elseif ($rpf) { 'shaders.rpf trovato' } else { "shaders.rpf non c'è in questa cartella: non è quella del gioco" }
    $g.DrawString($rpfText, $fontText, $(if ($rpf) { $whiteBrush } else { $redBrush }), (New-Object System.Drawing.RectangleF(($px + (S 68)), $ry, ($bx - $px - (S 80)), (S 36))), $trim)

    $ey = $y + (S 200)
    $hasExe = [bool]($set.exe -and (Test-Path -LiteralPath $set.exe))
    Draw-Badge $g ($px + (S 26)) ($ey + (S 4)) $hasExe
    $ex = $px + (S 68)
    if ($hasExe) {
        $lead = 'eseguibile: '
        $g.DrawString($lead, $fontText, $whiteBrush, $ex, $ey + (S 4))
        $ex += [int]$g.MeasureString($lead, $fontText).Width
        $name = [System.IO.Path]::GetFileName($set.exe)
        [void](Draw-Heavy $g $name 20 $ex ($ey - (S 1)))
        $how = if ($set.exeHow -eq 'chosen') { "scelto a mano: $($set.exe)" } else { 'trovato nella cartella, accanto a shaders.rpf' }
        $hx = $px + (S 68)
        $g.DrawString($how, $fontSmall, $orangeBrush, (New-Object System.Drawing.RectangleF($hx, ($ey + (S 38)), ($bx - $hx - (S 12)), (S 28))), $trim)
    } else {
        $missing = if ($set.dir) { "eseguibile del gioco non trovato nella cartella: sceglilo" } else { "eseguibile: dopo la cartella" }
        $g.DrawString($missing, $fontText, $redBrush, (New-Object System.Drawing.RectangleF($ex, $ey, ($bx - $ex - (S 12)), (S 36))), $trim)
    }
    $exeFill = if (-not $hasExe -and $set.dir) { $pink } else { $idle }
    $exeText = if ($hasExe) { 'CAMBIA ESEGUIBILE' } else { 'SCEGLI ESEGUIBILE' }
    Draw-SettingsButton $g 'exe' (New-Object System.Drawing.Rectangle($bx, ($ey - (S 8)), $bw, (S 52))) $exeText $exeFill $fontPill

    # The resolution the scene is drawn at.
    $y += S 290 + (S 14)
    $g.FillRectangle($panel, $px, $y, $pw, (S 150))
    [void](Draw-Title $g 'Risoluzione' 36 ($px + (S 22)) ($y + (S 6)))
    $rx = $px + (S 24)
    foreach ($res in $resolutions.Keys) {
        $fill = if ($res -eq $set.res) { $pink } else { $idle }
        Draw-SettingsButton $g "res:$res" (New-Object System.Drawing.Rectangle($rx, ($y + (S 76)), (S 170), (S 54))) $resolutions[$res] $fill $fontPill
        $rx += S 186
    }
    $g.DrawString("la scena del gioco; l'immagine esce sempre a 4K, menu e testi compresi", $fontSmall, $whiteBrush, (New-Object System.Drawing.RectangleF(($rx + (S 8)), ($y + (S 70)), ($px + $pw - $rx - (S 30)), (S 66))), $wrap)

    # Foot: the shortcut, then SALVA and ANNULLA.
    $y += S 150 + (S 14)
    $g.FillRectangle($panel, $px, $y, $pw, (S 84))
    Draw-SettingsButton $g 'link' (New-Object System.Drawing.Rectangle(($px + (S 24)), ($y + (S 15)), (S 380), (S 54))) 'CREA COLLEGAMENTO SUL DESKTOP' $idle $fontPill
    $sx = $px + $pw - (S 24) - (S 190)
    Draw-SettingsButton $g 'save' (New-Object System.Drawing.Rectangle($sx, ($y + (S 15)), (S 190), (S 54))) 'SALVA' $pink $fontPill
    Draw-SettingsButton $g 'cancel' (New-Object System.Drawing.Rectangle(($sx - (S 206)), ($y + (S 15)), (S 190), (S 54))) 'ANNULLA' $idle $fontPill

    foreach ($o in $panel, $orangeBrush, $redBrush, $greyBrush, $fontText, $fontSmall, $fontPill, $trim, $wrap) { $o.Dispose() }
}

function Get-RectHit($rects, [System.Drawing.Point]$pt) {
    foreach ($k in $rects.Keys) { if ($rects[$k].Contains($pt)) { return $k } }
    ''
}

# Hover, press and click on drawn buttons: $state has hover, pressed and rects; $action gets the id.
function Add-DrawnButtons($f, $state, [scriptblock]$action) {
    $f.Tag = @{ state = $state; action = $action }
    $f.Add_MouseMove({
        param($s, $e)
        $st = $s.Tag.state
        $hit = Get-RectHit $st.rects $e.Location
        $s.Cursor = if ($hit) { [System.Windows.Forms.Cursors]::Hand } else { [System.Windows.Forms.Cursors]::Default }
        if ($hit -ne $st.hover) { $st.hover = $hit; $s.Invalidate() }
    })
    $f.Add_MouseLeave({ param($s, $e) if ($s.Tag.state.hover) { $s.Tag.state.hover = ''; $s.Invalidate() } })
    $f.Add_MouseDown({
        param($s, $e)
        if ($e.Button -ne 'Left') { return }
        $s.Tag.state.pressed = Get-RectHit $s.Tag.state.rects $e.Location
        $s.Invalidate()
    })
    $f.Add_MouseUp({
        param($s, $e)
        $st = $s.Tag.state
        $was = $st.pressed
        $st.pressed = ''
        $s.Invalidate(); $s.Update()
        if ($was -and $was -eq (Get-RectHit $st.rects $e.Location)) { & $s.Tag.action $was }
        if (-not $s.IsDisposed) { $s.Invalidate() }
    })
}

function New-DrawnForm([string]$title, $size) {
    $f = New-Object System.Windows.Forms.Form
    Set-WindowLook $f $title
    $f.ClientSize = $size
    $f.FormBorderStyle = 'FixedSingle'
    $f.MaximizeBox = $false
    $f.BackColor = $basePurple
    $f.GetType().GetProperty('DoubleBuffered', [System.Reflection.BindingFlags]'NonPublic,Instance').SetValue($f, $true, $null)
    $f
}

# The Settings window; true when saved. -First: GIOCA without a game folder.
function Show-Settings($owner, [switch]$First) {
    Reset-Settings
    if ($First) {
        $set.note = if (-not (Test-GameDir $set.dir)) { 'Prima di giocare: scegli la cartella del gioco.' } else { "Prima di giocare: scegli l'eseguibile del gioco." }
    }
    $f = New-DrawnForm 'VI Port - Impostazioni' (Get-SettingsSize)
    $f.MinimizeBox = $false
    $f.ShowInTaskbar = $false
    $f.StartPosition = 'CenterParent'
    $set.form = $f
    $f.Add_Paint({ param($s, $e) Draw-Settings $e.Graphics $s.ClientSize.Width $s.ClientSize.Height })
    Add-DrawnButtons $f $set { param($id) Invoke-SettingsAction $id }
    [void]$f.ShowDialog($owner)
    $f.Dispose()
    $set.form = $null
    $set.saved
}

function Test-GameReady { [bool]($gameDir -and $exe -and (Test-Path -LiteralPath $exe)) }

function Start-Game {
    Set-RunEnvironment
    # 4K: the scene at full size; 1440p: the title's own choice on Series X (2/3); Full HD: half.
    switch ($config.resolution) {
        '3840x2160' { $env:VICTORY_RENDER_SCALE = '1.0' }
        '1920x1080' { $env:VICTORY_RENDER_SCALE = '0.5' }
    }
    Start-Process $victory -ArgumentList 'run', "`"$exe`"", '--execute' -WorkingDirectory $dataRoot
}

# GIOCA: the Settings first when the game is not found; then the preparation window (every start
# checks shaders, textures and pipelines; what is ready is skipped quickly), which starts the game.
function Invoke-Play {
    if (-not (Test-GameReady)) {
        if (-not (Show-Settings $form -First) -or -not (Test-GameReady)) { return }
    }
    Set-RunEnvironment
    $buildStamp = Get-BuildStamp
    if ($config.preparedFor -ne $buildStamp) {
        # After a new build the pack's completion list is out of date.
        $listed = Join-Path $cacheDir 'pipelines\prebuilt-pipelines.txt'
        try { if (Test-Path -LiteralPath $listed) { Remove-Item -LiteralPath $listed -ErrorAction Stop } }
        catch { [System.Windows.Forms.MessageBox]::Show("Preparazione non riuscita: $($_.Exception.Message)"); return }
    }
    $prep.buildStamp = $buildStamp
    $started = Show-Preparation $form -Runner -OnReady {
        $config.preparedFor = $prep.buildStamp
        Save-Config
        Start-Game
    }
    if ($started) { $form.Close() }
}

# -Picture with -Screen: the first screen or the Settings drawn into a picture, nothing shown.
if ($Picture -and $Screen) {
    if ($Screen -eq 'settings') {
        Reset-Settings
        if ($SettingsDir) { Set-SettingsGame $SettingsDir }
        $size = Get-SettingsSize
    } else {
        if ($Screen -in 'hover', 'pressed') { $ui.hover = 'play' }
        if ($Screen -eq 'pressed') { $ui.pressed = 'play' }
        $size = $mainSize
    }
    $bmp = New-Object System.Drawing.Bitmap($size.Width, $size.Height)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    if ($Screen -eq 'settings') { Draw-Settings $g $size.Width $size.Height } else { Draw-Main $g $size.Width $size.Height }
    $g.Dispose()
    $bmp.Save($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Picture), [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
    exit 0
}

$form = New-DrawnForm 'VI Port' $mainSize
$form.StartPosition = 'CenterScreen'
$form.Add_Paint({ param($s, $e) Draw-Main $e.Graphics $s.ClientSize.Width $s.ClientSize.Height })
Add-DrawnButtons $form $ui {
    param($id)
    if ($ui.busy) { return }
    $ui.busy = $true
    try {
        switch ($id) {
            'gear' { [void](Show-Settings $form) }
            'play' { Invoke-Play }
        }
    } finally { $ui.busy = $false }
}
[void]$form.ShowDialog()
