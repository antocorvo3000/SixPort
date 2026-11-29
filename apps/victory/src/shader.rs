//! Survey shader containers: bitcode, console additions and native code.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::Result;
use victory_game::sgd5;
use victory_shader::gfx10::{self, Instruction};
use victory_shader::{Container, DxilProgram, FourCC, HwStage, ShaderError, native_programs};

/// Files above this size are skipped (read whole into memory for now).
pub(crate) const MAX_FILE: u64 = 2 << 30;

/// A shader container in a file: as is, or packed in an SGD5 record.
pub(crate) enum Source<'a> {
    Raw { offset: usize, data: &'a [u8] },
    Packed(sgd5::Record<'a>),
}

impl Source<'_> {
    /// The container bytes; `None` if a packed record is corrupt.
    pub(crate) fn bytes(&self) -> Option<Cow<'_, [u8]>> {
        match self {
            Source::Raw { data, .. } => Some(Cow::Borrowed(data)),
            Source::Packed(r) => r.unpack().map(Cow::Owned),
        }
    }

    pub(crate) fn label(&self) -> String {
        match self {
            Source::Raw { offset, .. } => format!("@{offset:#x}"),
            Source::Packed(r) => format!("@{:#x} {}", r.offset, r.name.unwrap_or("?")),
        }
    }
}

/// The packed records of SGD5 data, and every container stored as is (the
/// executable keeps some records uncompressed), found by its magic.
pub(crate) fn sources(data: &[u8]) -> Vec<Source<'_>> {
    let mut out: Vec<Source<'_>> = Vec::new();
    if sgd5::is_sgd5(data) {
        out.extend(sgd5::records(data).into_iter().map(Source::Packed));
    }
    let raw = memchr::memmem::find_iter(data, b"DXBC")
        .filter(|&offset| Container::parse(&data[offset..]).is_ok())
        .map(|offset| Source::Raw {
            offset,
            data: &data[offset..],
        });
    out.extend(raw);
    out
}

#[derive(Default)]
struct Totals {
    containers: usize,
    with_dxil_part: usize,
    with_bitcode: usize,
    standard_layout: usize,
    xdat: usize,
    xbop: usize,
    kinds: BTreeMap<String, usize>,
    with_native: usize,
    native_stages: BTreeMap<HwStage, usize>,
    native_errors: BTreeMap<String, usize>,
    decoded: usize,
    instructions: usize,
    unnamed: BTreeMap<String, usize>,
    decode_errors: BTreeMap<&'static str, usize>,
    files_with_shaders: usize,
}

pub fn run(paths: Vec<PathBuf>, verbose: bool, disasm: bool) -> Result<()> {
    let paths = crate::default_paths(paths)?;
    let mut t = Totals::default();
    for root in &paths {
        for entry in walkdir::WalkDir::new(root)
            .into_iter()
            .filter_map(Result::ok)
        {
            if !entry.file_type().is_file() {
                continue;
            }
            let path = entry.path();
            if entry.metadata().map(|m| m.len()).unwrap_or(0) > MAX_FILE {
                eprintln!("skipping large file {}", path.display());
                continue;
            }
            let Ok(data) = std::fs::read(path) else {
                continue;
            };
            let mut found_here = 0;
            for source in sources(&data) {
                let Some(bytes) = source.bytes() else {
                    eprintln!("corrupt record {}{}", path.display(), source.label());
                    continue;
                };
                let Ok(container) = Container::parse(&bytes) else {
                    continue;
                };
                found_here += 1;
                t.containers += 1;
                let dxil = container.part(FourCC::DXIL);
                t.with_dxil_part += usize::from(dxil.is_some());
                let program = dxil.and_then(|p| DxilProgram::parse(p.data).ok());
                let mut listing = Vec::new();
                // Independent of the bitcode: titles may strip it.
                let native = match dxil.map(|p| native_programs(p.data)) {
                    Some(Ok(programs)) if !programs.is_empty() => {
                        t.with_native += 1;
                        let mut list = Vec::new();
                        for n in &programs {
                            *t.native_stages.entry(n.stage).or_default() += 1;
                            list.push(format!("{:?} {} B", n.stage, n.code.len()));
                            match gfx10::decode(&n.code) {
                                Ok(insts) => {
                                    t.decoded += 1;
                                    t.instructions += insts.len();
                                    for i in insts.iter().filter(|i| i.name().is_none()) {
                                        let key = format!("{:?} {:#x}", i.encoding, i.opcode);
                                        *t.unnamed.entry(key).or_default() += 1;
                                    }
                                    if disasm {
                                        listing
                                            .extend(n.layout.iter().map(|p| format!("    {p:?}")));
                                        listing.extend(n.used.iter().map(|u| format!("    {u:?}")));
                                        listing.extend(
                                            insts.iter().map(|i| format_instruction(i, n.wave64)),
                                        );
                                    }
                                }
                                Err(e) => {
                                    let reason = match e {
                                        ShaderError::Isa { reason, .. } => reason,
                                        _ => "other",
                                    };
                                    *t.decode_errors.entry(reason).or_default() += 1;
                                    list.push(format!("({e})"));
                                }
                            }
                        }
                        format!(", native {}", list.join(" "))
                    }
                    Some(Err(e)) => {
                        *t.native_errors.entry(e.to_string()).or_default() += 1;
                        format!(", native: {e}")
                    }
                    _ => String::new(),
                };
                let line = match &program {
                    Some(p) => {
                        t.with_bitcode += 1;
                        let x = p.xbox_extras();
                        t.standard_layout += usize::from(p.is_standard_layout());
                        t.xdat += usize::from(x.xdat);
                        t.xbop += usize::from(x.xbop);
                        *t.kinds.entry(format!("{:?}", p.kind)).or_default() += 1;
                        format!(
                            "{:?} sm{}.{} bitcode {} B, xdat {}, xbop {}",
                            p.kind,
                            p.shader_model.0,
                            p.shader_model.1,
                            p.bitcode.len(),
                            x.xdat,
                            x.xbop
                        )
                    }
                    None => "no parsable DXIL program".to_owned(),
                } + &native;
                if verbose {
                    println!("{}{}: {line}", path.display(), source.label());
                    for l in &listing {
                        println!("{l}");
                    }
                }
            }
            t.files_with_shaders += usize::from(found_here > 0);
        }
    }
    println!(
        "containers found       {} (in {} files)",
        t.containers, t.files_with_shaders
    );
    println!("  with DXIL part       {}", t.with_dxil_part);
    println!("  with LLVM bitcode    {}", t.with_bitcode);
    println!("  PC-standard layout   {}", t.standard_layout);
    println!("  XDAT prefix          {}", t.xdat);
    println!("  xbop trailer         {}", t.xbop);
    for (k, n) in &t.kinds {
        println!("  {k:<20} {n}");
    }
    println!("  with native code     {}", t.with_native);
    for (stage, n) in &t.native_stages {
        println!("    {:<18} {n}", format!("{stage:?}"));
    }
    for (e, n) in &t.native_errors {
        println!("  native unreadable    {n}: {e}");
    }
    if t.with_native > 0 {
        println!(
            "  decoded programs     {} ({} instructions)",
            t.decoded, t.instructions
        );
        for (e, n) in &t.decode_errors {
            println!("  decode failed        {n}: {e}");
        }
        let mut unnamed: Vec<_> = t.unnamed.iter().collect();
        unnamed.sort_by_key(|&(_, n)| std::cmp::Reverse(*n));
        for (op, n) in unnamed.iter().take(10) {
            println!("  opcode not in table  {op} x{n}");
        }
    }
    if t.containers == 0 {
        println!("(none found: shaders may sit in compressed or encrypted archives)");
    }
    Ok(())
}

fn format_instruction(i: &Instruction, wave64: bool) -> String {
    let words: Vec<_> = i.words.iter().map(|w| format!("{w:08X}")).collect();
    let text = match i.name() {
        Some(_) => i.text(wave64),
        None => format!("<{:?} {:#x}>", i.encoding, i.opcode),
    };
    format!("    {:06x}: {:<44} {text}", i.offset, words.join(" "))
}

pub fn dump(
    hashes: &[String],
    source_paths: Vec<PathBuf>,
    out_dir: Option<&std::path::Path>,
    validate: bool,
) -> Result<()> {
    use std::collections::BTreeMap;
    use std::io::{Read, Seek, SeekFrom};

    let wanted: Vec<String> = hashes
        .iter()
        .map(|h| h.trim().to_ascii_lowercase())
        .filter(|h| !h.is_empty())
        .collect();
    anyhow::ensure!(!wanted.is_empty(), "at least one --hash is required");

    let paths = if source_paths.is_empty() {
        crate::default_paths(vec![])?
    } else {
        source_paths
    };

    if let Some(dir) = out_dir {
        std::fs::create_dir_all(dir)?;
    }

    let mut found: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let matches_wanted = |hex: &str| -> bool {
        wanted.iter().any(|w| hex.starts_with(w.as_str()))
    };

    for root in &paths {
        if root.is_file() && root.file_name().is_some_and(|n| n == "known-shaders.bin") {
            let file = std::fs::File::open(root)?;
            let len = file.metadata()?.len();
            let mut r = std::io::BufReader::new(file);
            let mut at = 0u64;
            let mut head = [0u8; 37];
            while r.read_exact(&mut head).is_ok() {
                let size = u32::from_le_bytes(head[33..37].try_into().unwrap());
                let end = at + 37 + u64::from(size);
                if end > len {
                    break;
                }
                let h32: [u8; 32] = head[1..33].try_into().unwrap();
                let hex = blake3::Hash::from_bytes(h32).to_hex()[..16].to_owned();
                if matches_wanted(&hex) && !found.contains_key(&hex) {
                    let mut bytes = vec![0u8; size as usize];
                    if r.read_exact(&mut bytes).is_ok() {
                        found.insert(hex, bytes);
                    } else {
                        break;
                    }
                } else if r.seek(SeekFrom::Current(i64::from(size))).is_err() {
                    break;
                }
                at = end;
            }
            continue;
        }

        for entry in walkdir::WalkDir::new(root).into_iter().filter_map(Result::ok) {
            if !entry.file_type().is_file() {
                continue;
            }
            if entry.metadata().map(|m| m.len()).unwrap_or(0) > MAX_FILE {
                continue;
            }
            let Ok(data) = std::fs::read(entry.path()) else {
                continue;
            };
            for source in sources(&data) {
                let Some(bytes) = source.bytes() else {
                    continue;
                };
                let hex = blake3::hash(&bytes).to_hex()[..16].to_owned();
                if matches_wanted(&hex) && !found.contains_key(&hex) {
                    found.insert(hex, bytes.into_owned());
                }
            }
        }
    }

    let dxc = dxc_path();
    let mut validator = if validate {
        #[cfg(windows)]
        {
            let dll = victory_shader::emit::validator::Validator::default_path();
            Some(
                victory_shader::emit::validator::Validator::load(dll.as_deref())
                    .map_err(anyhow::Error::msg)?,
            )
        }
        #[cfg(not(windows))]
        {
            None::<()>
        }
    } else {
        None
    };

    for (hex, bytes) in &found {
        let mut gfx_out = String::new();
        let container = Container::parse(bytes)?;
        let dxil = container
            .part(FourCC::DXIL)
            .ok_or_else(|| anyhow::anyhow!("{hex}: missing DXIL part"))?;
        let programs = native_programs(dxil.data)?;
        for n in &programs {
            use std::fmt::Write;
            let _ = writeln!(
                gfx_out,
                "=== {hex} stage={:?} wave64={} vgprs={} code_bytes={} ===",
                n.stage,
                n.wave64,
                n.vgprs,
                n.code.len()
            );
            let _ = writeln!(gfx_out, "io: {:?}", n.io);
            for p in &n.layout {
                let _ = writeln!(gfx_out, "  layout: {p:?}");
            }
            for u in &n.used {
                let _ = writeln!(gfx_out, "  used:   {u:?}");
            }
            let insts = gfx10::decode(&n.code)?;
            let _ = writeln!(gfx_out, "native_instructions: {}", insts.len());
            for i in &insts {
                let _ = writeln!(gfx_out, "{}", format_instruction(i, n.wave64));
            }
        }

        let mut host = victory_shader::emit::translate(bytes)?;
        let census = victory_shader::emit::census::take(&host.dxil);
        #[cfg(windows)]
        if let Some(v) = validator.as_mut() {
            v.validate(&mut host.dxil).map_err(anyhow::Error::msg)?;
        }

        let dxil_text = match dxc.as_deref() {
            Some(path) => run_dxc_dumpbin(path, &host.dxil)?,
            None => "(dxc.exe not found)".to_owned(),
        };

        let mut summary = format!(
            "=== {hex} translated stage={:?} dxil_bytes={} user_data_dwords={} root_cbvs={:?} root_srvs={:?} root_uavs={:?} ===",
            host.stage,
            host.dxil.len(),
            host.user_data_dwords(),
            host.root_cbvs,
            host.root_srvs,
            host.root_uavs,
        );
        if let Some(c) = &census {
            use std::fmt::Write;
            let _ = write!(summary, "\ncensus:");
            for (k, v) in victory_shader::emit::census::KINDS.iter().zip(&c.counts) {
                if *v != 0 {
                    let _ = write!(summary, " {k}={v}");
                }
            }
        }

        if let Some(dir) = out_dir {
            std::fs::write(dir.join(format!("{hex}.gfx10.txt")), &gfx_out)?;
            std::fs::write(dir.join(format!("{hex}.dxil")), &host.dxil)?;
            std::fs::write(dir.join(format!("{hex}.dxil.ll")), &dxil_text)?;
            std::fs::write(dir.join(format!("{hex}.summary.txt")), format!("{summary}\n"))?;
            println!("{summary}");
        } else {
            println!("{summary}");
            println!("{gfx_out}");
            println!("{dxil_text}");
        }
    }

    for w in &wanted {
        if !found.keys().any(|k| k.starts_with(w.as_str())) {
            eprintln!("not found: {w}");
        }
    }

    Ok(())
}

fn dxc_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("VICTORY_PC_DXC") {
        let p = PathBuf::from(p);
        if p.exists() {
            return Some(p);
        }
    }
    #[cfg(windows)]
    {
        let p = victory_shader::emit::validator::Validator::default_path()?
            .with_file_name("dxc.exe");
        if p.exists() {
            return Some(p);
        }
    }
    None
}

fn run_dxc_dumpbin(dxc: &std::path::Path, dxil: &[u8]) -> Result<String> {
    let tmp = std::env::temp_dir().join(format!("victory-dump-{}.dxil", std::process::id()));
    std::fs::write(&tmp, dxil)?;
    let out = std::process::Command::new(dxc)
        .arg("-dumpbin")
        .arg(&tmp)
        .output();
    let _ = std::fs::remove_file(&tmp);
    let out = out?;
    anyhow::ensure!(
        out.status.success(),
        "dxc -dumpbin failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}
