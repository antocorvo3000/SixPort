//! `victory` started with no arguments (the release's `VIPort.exe`,
//! double-clicked): the launcher (`scripts/launcher.ps1`) with everything it
//! needs built in. The files are written to `%LOCALAPPDATA%\victory\launcher`
//! (rewritten whenever this executable carries different ones) and the
//! script is started hidden with this executable as its `victory.exe` and
//! this executable's folder as the first place to look for the game.

use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result};

/// What the launcher reads from its own folder. None of it comes from the
/// game: the script, the project's logo and default background, the title font with its licence
/// (OFL) and the list of pipelines the AMD driver must not be given.
const FILES: &[(&str, &[u8])] = &[
    (
        "launcher.ps1",
        include_bytes!("../../../scripts/launcher.ps1"),
    ),
    ("logo.png", include_bytes!("../../../docs/logo.png")),
    (
        "background-default.jpg",
        include_bytes!("../../../docs/background.jpg"),
    ),
    (
        "KaushanScript-Regular.ttf",
        include_bytes!("../../../fonts/KaushanScript-Regular.ttf"),
    ),
    ("OFL.txt", include_bytes!("../../../fonts/OFL.txt")),
    ("skip-amd.txt", include_bytes!("../../../docs/skip-amd.txt")),
];

const CREATE_NO_WINDOW: u32 = 0x0800_0000;

pub fn start() -> Result<()> {
    // Double-clicked: the console Windows opened for this process alone goes away.
    let own_console = own_console();
    if own_console {
        free_console();
    }
    let result = open();
    match &result {
        Ok(()) if !own_console => {
            eprintln!("launcher started (`victory --help` lists the commands)");
        }
        Ok(()) => {}
        Err(e) => message_box(&format!("VI Port: the launcher could not start.\n\n{e:#}")),
    }
    result
}

fn open() -> Result<()> {
    let exe = std::env::current_exe().context("this executable's path")?;
    let exe_dir = exe
        .parent()
        .context("this executable's folder")?
        .to_path_buf();
    let dir = data_dir()?;
    unpack(&dir)?;
    let powershell = std::env::var_os("SystemRoot")
        .map(|root| PathBuf::from(root).join(r"System32\WindowsPowerShell\v1.0\powershell.exe"))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| PathBuf::from("powershell.exe"));
    Command::new(powershell)
        .args([
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-WindowStyle",
            "Hidden",
            "-File",
        ])
        .arg(dir.join("launcher.ps1"))
        .arg("-Victory")
        .arg(&exe)
        .arg("-ExeDir")
        .arg(&exe_dir)
        .current_dir(&dir)
        // No handles of a console this process may have just let go of.
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .context("start PowerShell")?;
    Ok(())
}

fn data_dir() -> Result<PathBuf> {
    let base = std::env::var_os("LOCALAPPDATA").context("LOCALAPPDATA is not set")?;
    Ok(PathBuf::from(base).join("victory").join("launcher"))
}

/// Writes each file whose content differs from the built-in one (through a
/// temporary file, so a launcher already running never reads half of one).
fn unpack(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    for (name, bytes) in FILES {
        let path = dir.join(name);
        if std::fs::read(&path).is_ok_and(|old| old == *bytes) {
            continue;
        }
        let tmp = dir.join(format!("{name}.new"));
        std::fs::write(&tmp, bytes).with_context(|| format!("write {}", tmp.display()))?;
        std::fs::rename(&tmp, &path).with_context(|| format!("write {}", path.display()))?;
    }
    Ok(())
}

/// Whether this process is the only one on its console: Windows made it
/// for the double click (from a terminal, the shell shares it).
fn own_console() -> bool {
    let mut ids = [0u32; 2];
    // SAFETY: the buffer holds `ids.len()` process ids.
    let n = unsafe {
        windows_sys::Win32::System::Console::GetConsoleProcessList(
            ids.as_mut_ptr(),
            ids.len() as u32,
        )
    };
    n == 1
}

fn free_console() {
    // SAFETY: plain calls on this process's own console.
    unsafe {
        let window = windows_sys::Win32::System::Console::GetConsoleWindow();
        if !window.is_null() {
            windows_sys::Win32::UI::WindowsAndMessaging::ShowWindow(
                window,
                windows_sys::Win32::UI::WindowsAndMessaging::SW_HIDE,
            );
        }
        windows_sys::Win32::System::Console::FreeConsole();
    }
}

fn message_box(text: &str) {
    let wide = |s: &str| s.encode_utf16().chain(Some(0)).collect::<Vec<u16>>();
    let (text, title) = (wide(text), wide("VI Port"));
    // SAFETY: both strings end with a zero.
    unsafe {
        windows_sys::Win32::UI::WindowsAndMessaging::MessageBoxW(
            std::ptr::null_mut(),
            text.as_ptr(),
            title.as_ptr(),
            windows_sys::Win32::UI::WindowsAndMessaging::MB_ICONERROR,
        );
    }
}
