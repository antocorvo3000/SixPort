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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, HashSet};
    use victory_shader::gfx10::Encoding;

    /// Run with VICTORY_PAGE_LOTS=1, VICTORY_SHADER_PAGES=1 and VICTORY_SHADER_CENSUS=1.
    #[test]
    #[ignore = "reads the title's shader archive"]
    fn shaders_rpf_page_table_census() {
        use victory_shader::emit::{census, shader_pages_enabled, translate};

        assert!(shader_pages_enabled() && census::enabled());
        let path = std::env::var_os("VICTORY_SHADERS_RPF")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"F:\GTA6.Xbox.v1.0.2.1\shaders.rpf"));
        let data = std::fs::read(path).expect("read shader archive");
        let mut seen = HashSet::new();
        let mut totals = [[0u32; 3]; census::PAGE_ACCESS_KINDS.len()];
        let mut stages = BTreeMap::<_, usize>::new();
        let (mut attempted, mut legacy, mut failed) = (0, 0, 0);
        for source in sources(&data) {
            let Some(bytes) = source.bytes() else {
                continue;
            };
            let Ok(container) = Container::parse(&bytes) else {
                continue;
            };
            let Some(dxil) = container.part(FourCC::DXIL) else {
                continue;
            };
            if !seen.insert(blake3::hash(dxil.data)) || !(seen.len() - 1).is_multiple_of(509) {
                continue;
            }
            attempted += 1;
            let Ok(shader) = translate(&bytes) else {
                failed += 1;
                let _ = census::take(&[]);
                continue;
            };
            let ops = census::take(&shader.dxil);
            if !shader.paged {
                legacy += 1;
                continue;
            }
            *stages.entry(shader.stage).or_default() += 1;
            let ops = ops.expect("census for translated DXIL").page_ops;
            for (total, counts) in totals.iter_mut().zip(ops) {
                for (sum, n) in total.iter_mut().zip(counts) {
                    *sum += n;
                }
            }
        }
        println!("attempted={attempted} legacy={legacy} failed={failed} paged={stages:?}");
        for (kind, [directory, entries, data]) in census::PAGE_ACCESS_KINDS.iter().zip(totals) {
            println!("{kind}: directory={directory} level2={entries} data={data}");
        }
        assert!(totals.iter().any(|&[_, _, data]| data != 0));
    }

    #[derive(Default)]
    struct Census {
        sources: usize,
        corrupt_records: usize,
        containers: usize,
        with_dxil: usize,
        duplicate_dxil: usize,
        unique_dxil: usize,
        native_errors: usize,
        programs: usize,
        duplicate_code: usize,
        decoded: usize,
        decode_errors: usize,
        total_instructions: usize,
        stages: BTreeMap<HwStage, usize>,
        // Opcode histograms by category
        mubuf_load: BTreeMap<String, usize>,
        mubuf_store: BTreeMap<String, usize>,
        mubuf_atomic32: BTreeMap<String, usize>,
        mubuf_atomic64: BTreeMap<String, usize>,
        mubuf_other: BTreeMap<String, usize>,
        mtbuf: BTreeMap<String, usize>,
        mtbuf_formats: BTreeMap<u8, usize>,
        smem_s_load: BTreeMap<String, usize>,
        smem_s_buffer_load: BTreeMap<String, usize>,
        smem_other: BTreeMap<String, usize>,
        mimg: BTreeMap<String, usize>,
        flat: BTreeMap<String, usize>,
        global: BTreeMap<String, usize>,
        scratch: BTreeMap<String, usize>,
        // Program-level classifications (vector buffer = MUBUF load/store/atomic + MTBUF)
        vec_buf_only: usize,
        vec_buf_and_tex: usize,
        tex_only_no_vec_buf: usize,
        neither_vec_buf_nor_tex: usize,
        // Program-level classifications (any buffer = vector buffer or s_buffer_load)
        any_buf_only: usize,
        any_buf_and_tex: usize,
        tex_only_no_any_buf: usize,
        neither_any_buf_nor_tex: usize,
        with_s_load: usize,
        with_s_buffer_load: usize,
        with_flat: usize,
        with_global: usize,
        with_scratch: usize,
        top_programs: Vec<ProgramStats>,
    }

    #[derive(Clone)]
    struct ProgramStats {
        hash: String,
        label: String,
        stage: HwStage,
        instructions: usize,
        buf_load: usize,
        buf_store: usize,
        tbuffer: usize,
        buf_atomic32: usize,
        buf_atomic64: usize,
        s_load: usize,
        s_buffer_load: usize,
        mimg: usize,
        flat: usize,
        global: usize,
        scratch: usize,
    }

    impl ProgramStats {
        fn vec_buf(&self) -> usize {
            self.buf_load + self.buf_store + self.tbuffer + self.buf_atomic32 + self.buf_atomic64
        }
    }

    fn op_label(inst: &Instruction) -> String {
        match inst.name() {
            Some(n) => n.to_owned(),
            None => format!("<{:?} {:#x}>", inst.encoding, inst.opcode),
        }
    }

    fn bump(map: &mut BTreeMap<String, usize>, key: String) {
        *map.entry(key).or_default() += 1;
    }

    fn sum_map(map: &BTreeMap<String, usize>) -> usize {
        map.values().sum()
    }

    fn print_histogram(title: &str, map: &BTreeMap<String, usize>) {
        println!("{title}: {} total", sum_map(map));
        let mut items: Vec<_> = map.iter().collect();
        items.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        for (op, count) in items {
            println!("  {count:>10}  {op}");
        }
    }

    /// Reads `F:\GTA6.Xbox.v1.0.2.1\shaders.rpf` read-only, decodes every unique
    /// native GFX10 program without translating to DXIL or writing any cache,
    /// and prints a memory-instruction census.
    ///
    /// Run with:
    /// `cargo test -p victory -- shader::tests::shaders_rpf_memory_census --ignored --nocapture`
    #[test]
    #[ignore = "reads F:\\GTA6.Xbox.v1.0.2.1\\shaders.rpf"]
    fn shaders_rpf_memory_census() {
        let path = std::env::var_os("VICTORY_SHADERS_RPF")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"F:\GTA6.Xbox.v1.0.2.1\shaders.rpf"));
        let data = std::fs::read(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));

        let mut c = Census::default();
        let mut seen_dxil = HashSet::new();
        let mut seen_code = HashSet::new();

        for source in sources(&data) {
            c.sources += 1;
            let label = source.label();
            let Some(bytes) = source.bytes() else {
                c.corrupt_records += 1;
                continue;
            };
            let Ok(container) = Container::parse(&bytes) else {
                continue;
            };
            c.containers += 1;
            let Some(dxil) = container.part(FourCC::DXIL) else {
                continue;
            };
            c.with_dxil += 1;
            if !seen_dxil.insert(blake3::hash(dxil.data)) {
                c.duplicate_dxil += 1;
                continue;
            }
            c.unique_dxil += 1;
            let hash = blake3::hash(&bytes).to_hex()[..16].to_owned();
            let programs = match native_programs(dxil.data) {
                Ok(p) => p,
                Err(_) => {
                    c.native_errors += 1;
                    continue;
                }
            };
            for n in programs {
                c.programs += 1;
                *c.stages.entry(n.stage).or_default() += 1;
                if !seen_code.insert(blake3::hash(&n.code)) {
                    c.duplicate_code += 1;
                }
                let insts = match gfx10::decode(&n.code) {
                    Ok(i) => i,
                    Err(_) => {
                        c.decode_errors += 1;
                        continue;
                    }
                };
                c.decoded += 1;
                c.total_instructions += insts.len();

                let mut ps = ProgramStats {
                    hash: hash.clone(),
                    label: label.clone(),
                    stage: n.stage,
                    instructions: insts.len(),
                    buf_load: 0,
                    buf_store: 0,
                    tbuffer: 0,
                    buf_atomic32: 0,
                    buf_atomic64: 0,
                    s_load: 0,
                    s_buffer_load: 0,
                    mimg: 0,
                    flat: 0,
                    global: 0,
                    scratch: 0,
                };

                for inst in &insts {
                    let name = inst.name();
                    let label_op = op_label(inst);
                    match inst.encoding {
                        Encoding::Mubuf => match name {
                            Some(op) if op.starts_with("buffer_load_") => {
                                ps.buf_load += 1;
                                bump(&mut c.mubuf_load, label_op);
                            }
                            Some(op) if op.starts_with("buffer_store_") => {
                                ps.buf_store += 1;
                                bump(&mut c.mubuf_store, label_op);
                            }
                            Some(op) if op.starts_with("buffer_atomic_") && op.ends_with("_x2") => {
                                ps.buf_atomic64 += 1;
                                bump(&mut c.mubuf_atomic64, label_op);
                            }
                            Some(op) if op.starts_with("buffer_atomic_") => {
                                ps.buf_atomic32 += 1;
                                bump(&mut c.mubuf_atomic32, label_op);
                            }
                            _ => bump(&mut c.mubuf_other, label_op),
                        },
                        Encoding::Mtbuf => {
                            ps.tbuffer += 1;
                            bump(&mut c.mtbuf, label_op);
                            if let gfx10::Fields::Buffer { format: Some(format), .. } = inst.fields(n.wave64) {
                                *c.mtbuf_formats.entry(format).or_default() += 1;
                            }
                        }
                        Encoding::Smem => match name {
                            Some(op) if op.starts_with("s_load_") => {
                                ps.s_load += 1;
                                bump(&mut c.smem_s_load, label_op);
                            }
                            Some(op) if op.starts_with("s_buffer_load_") => {
                                ps.s_buffer_load += 1;
                                bump(&mut c.smem_s_buffer_load, label_op);
                            }
                            _ => bump(&mut c.smem_other, label_op),
                        },
                        Encoding::Mimg => {
                            ps.mimg += 1;
                            bump(&mut c.mimg, label_op);
                        }
                        Encoding::Flat => {
                            ps.flat += 1;
                            bump(&mut c.flat, label_op);
                        }
                        Encoding::Global => {
                            ps.global += 1;
                            bump(&mut c.global, label_op);
                        }
                        Encoding::Scratch => {
                            ps.scratch += 1;
                            bump(&mut c.scratch, label_op);
                        }
                        _ => {}
                    }
                }

                let has_vec_buf = ps.vec_buf() > 0;
                let has_any_buf = has_vec_buf || ps.s_buffer_load > 0;
                let has_tex = ps.mimg > 0;

                match (has_vec_buf, has_tex) {
                    (true, false) => c.vec_buf_only += 1,
                    (true, true) => c.vec_buf_and_tex += 1,
                    (false, true) => c.tex_only_no_vec_buf += 1,
                    (false, false) => c.neither_vec_buf_nor_tex += 1,
                }
                match (has_any_buf, has_tex) {
                    (true, false) => c.any_buf_only += 1,
                    (true, true) => c.any_buf_and_tex += 1,
                    (false, true) => c.tex_only_no_any_buf += 1,
                    (false, false) => c.neither_any_buf_nor_tex += 1,
                }
                c.with_s_load += usize::from(ps.s_load > 0);
                c.with_s_buffer_load += usize::from(ps.s_buffer_load > 0);
                c.with_flat += usize::from(ps.flat > 0);
                c.with_global += usize::from(ps.global > 0);
                c.with_scratch += usize::from(ps.scratch > 0);

                c.top_programs.push(ps);
            }
        }

        println!("=== shaders.rpf memory census ({}) ===", path.display());
        println!(
            "sources={} corrupt={} containers={} with_dxil={} dup_dxil={} unique_dxil={} native_err={}",
            c.sources,
            c.corrupt_records,
            c.containers,
            c.with_dxil,
            c.duplicate_dxil,
            c.unique_dxil,
            c.native_errors
        );
        println!(
            "programs={} dup_code={} decoded={} decode_err={} instructions={}",
            c.programs, c.duplicate_code, c.decoded, c.decode_errors, c.total_instructions
        );
        println!("stages: {:?}", c.stages);
        println!();

        let vec_buf_total = sum_map(&c.mubuf_load)
            + sum_map(&c.mubuf_store)
            + sum_map(&c.mtbuf)
            + sum_map(&c.mubuf_atomic32)
            + sum_map(&c.mubuf_atomic64);
        println!("VECTOR BUFFER ACCESSES TOTAL: {vec_buf_total}");
        print_histogram("  buffer_load (MUBUF)", &c.mubuf_load);
        print_histogram("  buffer_store (MUBUF)", &c.mubuf_store);
        print_histogram("  tbuffer (MTBUF typed)", &c.mtbuf);
        println!("  MTBUF format codes: {:?}", c.mtbuf_formats);
        print_histogram("  buffer_atomic 32-bit (MUBUF)", &c.mubuf_atomic32);
        print_histogram("  buffer_atomic 64-bit (MUBUF *_x2)", &c.mubuf_atomic64);
        if !c.mubuf_other.is_empty() {
            print_histogram("  MUBUF other", &c.mubuf_other);
        }
        println!();

        println!(
            "SCALAR MEMORY LOADS TOTAL: {}",
            sum_map(&c.smem_s_load) + sum_map(&c.smem_s_buffer_load)
        );
        print_histogram("  s_load", &c.smem_s_load);
        print_histogram("  s_buffer_load", &c.smem_s_buffer_load);
        if !c.smem_other.is_empty() {
            print_histogram("  SMEM other", &c.smem_other);
        }
        println!();

        print_histogram("IMAGE / TEXTURE (MIMG)", &c.mimg);
        println!();

        print_histogram("FLAT", &c.flat);
        print_histogram("GLOBAL", &c.global);
        print_histogram("SCRATCH", &c.scratch);
        println!();

        println!("PROGRAM MIX (over {} decoded programs):", c.decoded);
        println!("  Vector buffers (MUBUF data / MTBUF) vs textures (MIMG):");
        println!("    only vector buffers : {}", c.vec_buf_only);
        println!("    vector buffers + tex: {}", c.vec_buf_and_tex);
        println!("    only textures       : {}", c.tex_only_no_vec_buf);
        println!("    neither             : {}", c.neither_vec_buf_nor_tex);
        println!("  Any buffers (vector buffers or s_buffer_load) vs textures (MIMG):");
        println!("    only buffers        : {}", c.any_buf_only);
        println!("    buffers + textures  : {}", c.any_buf_and_tex);
        println!("    only textures       : {}", c.tex_only_no_any_buf);
        println!("    neither             : {}", c.neither_any_buf_nor_tex);
        println!(
            "  Programs with: s_load={} s_buffer_load={} flat={} global={} scratch={}",
            c.with_s_load, c.with_s_buffer_load, c.with_flat, c.with_global, c.with_scratch
        );
        println!();

        c.top_programs.sort_by(|a, b| {
            b.vec_buf()
                .cmp(&a.vec_buf())
                .then_with(|| b.s_buffer_load.cmp(&a.s_buffer_load))
                .then_with(|| a.hash.cmp(&b.hash))
        });
        println!("TOP 20 PROGRAMS BY VECTOR BUFFER ACCESSES:");
        println!(
            "  {:>2}  {:<16}  {:<3}  {:>6}  {:>5}  {:>5}  {:>5}  {:>5}  {:>5}  {:>5}  {:>5}  {:>5}  {:>5}  label",
            "#", "hash", "stg", "vecbuf", "bload", "bstor", "tbuf", "bat32", "bat64", "sbuf", "sload", "mimg", "insts"
        );
        for (idx, p) in c.top_programs.iter().take(20).enumerate() {
            println!(
                "  {:>2}  {:<16}  {:?}   {:>6}  {:>5}  {:>5}  {:>5}  {:>5}  {:>5}  {:>5}  {:>5}  {:>5}  {:>5}  {}",
                idx + 1,
                p.hash,
                p.stage,
                p.vec_buf(),
                p.buf_load,
                p.buf_store,
                p.tbuffer,
                p.buf_atomic32,
                p.buf_atomic64,
                p.s_buffer_load,
                p.s_load,
                p.mimg,
                p.instructions,
                p.label
            );
        }
    }

    #[derive(Default, Clone, Copy)]
    struct StageOutcome {
        paged: usize,
        legacy: usize,
        failed_both: usize,
    }

    impl StageOutcome {
        fn total(self) -> usize {
            self.paged + self.legacy + self.failed_both
        }
    }

    struct EnvGuard {
        key: &'static str,
        prev: Option<std::ffi::OsString>,
    }

    impl EnvGuard {
        fn set(key: &'static str, value: &str) -> Self {
            let prev = std::env::var_os(key);
            if prev.as_deref() != Some(std::ffi::OsStr::new(value)) {
                // SAFETY: called on the test thread before spawning worker threads.
                unsafe { std::env::set_var(key, value) };
            }
            Self { key, prev }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            if std::env::var_os(self.key).as_deref() != self.prev.as_deref() {
                // SAFETY: worker threads have joined before this guard is dropped.
                unsafe {
                    match &self.prev {
                        Some(v) => std::env::set_var(self.key, v),
                        None => std::env::remove_var(self.key),
                    }
                }
            }
        }
    }

    fn refusal_reason(err: &ShaderError) -> String {
        match err {
            ShaderError::Unsupported { what, .. } => format!("{what} is not supported"),
            ShaderError::Isa { reason, .. } => (*reason).to_owned(),
            other => other.to_string(),
        }
    }

    /// Reads `F:\GTA6.Xbox.v1.0.2.1\shaders.rpf` read-only (no cache written),
    /// runs `victory_shader::emit::translate` with `VICTORY_PAGE_LOTS=1` and
    /// `VICTORY_SHADER_PAGES=1` in memory, and tallies paged translations,
    /// legacy fallbacks (grouped by refusal reason), and dual failures.
    ///
    /// Run with:
    /// `VICTORY_PAGE_LOTS=1 VICTORY_SHADER_PAGES=1 cargo test -p victory -- shader::tests::shaders_rpf_paged_coverage --ignored --nocapture`
    #[test]
    #[ignore = "reads F:\\GTA6.Xbox.v1.0.2.1\\shaders.rpf"]
    fn shaders_rpf_paged_coverage() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Mutex;

        let started = std::time::Instant::now();
        let _lot_guard = EnvGuard::set("VICTORY_PAGE_LOTS", "1");
        let _page_guard = EnvGuard::set("VICTORY_SHADER_PAGES", "1");
        assert!(
            victory_shader::emit::shader_pages_enabled(),
            "shader_pages_enabled() must be true"
        );

        let path = std::env::var_os("VICTORY_SHADERS_RPF")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"F:\GTA6.Xbox.v1.0.2.1\shaders.rpf"));
        let data = std::fs::read(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));

        let mut sources_count = 0usize;
        let mut corrupt_records = 0usize;
        let mut containers = 0usize;
        let mut with_dxil = 0usize;
        let mut duplicate_dxil = 0usize;
        let mut native_errors = 0usize;
        let mut native_programs_total = 0usize;
        let mut multi_program_containers = 0usize;
        let mut native_stages: BTreeMap<HwStage, usize> = BTreeMap::new();
        let mut seen_dxil = HashSet::new();
        let mut jobs: Vec<(Vec<u8>, Option<HwStage>)> = Vec::new();

        for source in sources(&data) {
            sources_count += 1;
            let Some(bytes) = source.bytes() else {
                corrupt_records += 1;
                continue;
            };
            let Ok(container) = Container::parse(&bytes) else {
                continue;
            };
            containers += 1;
            let Some(dxil) = container.part(FourCC::DXIL) else {
                continue;
            };
            with_dxil += 1;
            if !seen_dxil.insert(blake3::hash(dxil.data)) {
                duplicate_dxil += 1;
                continue;
            }
            let stage = match native_programs(dxil.data) {
                Ok(programs) => {
                    native_programs_total += programs.len();
                    if programs.len() > 1 {
                        multi_program_containers += 1;
                    }
                    for p in &programs {
                        *native_stages.entry(p.stage).or_default() += 1;
                    }
                    programs
                        .iter()
                        .find(|p| {
                            matches!(
                                p.stage,
                                HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms
                            )
                        })
                        .or_else(|| programs.first())
                        .map(|p| p.stage)
                }
                Err(_) => {
                    native_errors += 1;
                    None
                }
            };
            jobs.push((bytes.into_owned(), stage));
        }

        let threads = std::env::var("VICTORY_COVERAGE_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(8, |n| n.get().min(16)));

        let next = AtomicUsize::new(0);
        let done = AtomicUsize::new(0);
        let total_jobs = jobs.len();
        let merged_stages: Mutex<BTreeMap<Option<HwStage>, StageOutcome>> =
            Mutex::new(BTreeMap::new());
        let merged_refusals: Mutex<BTreeMap<String, usize>> = Mutex::new(BTreeMap::new());
        let merged_failed_both: Mutex<BTreeMap<String, usize>> = Mutex::new(BTreeMap::new());

        std::thread::scope(|s| {
            for _ in 0..threads.min(jobs.len().max(1)) {
                s.spawn(|| {
                    let mut local_stages: BTreeMap<Option<HwStage>, StageOutcome> = BTreeMap::new();
                    let mut local_refusals: BTreeMap<String, usize> = BTreeMap::new();
                    let mut local_failed_both: BTreeMap<String, usize> = BTreeMap::new();

                    loop {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        let Some((bytes, fallback_stage)) = jobs.get(idx) else {
                            break;
                        };
                        match victory_shader::emit::translate_with_refusal(bytes) {
                            (Ok(host), None) if host.paged => {
                                local_stages.entry(Some(host.stage)).or_default().paged += 1;
                            }
                            (Ok(host), paged_err) => {
                                local_stages.entry(Some(host.stage)).or_default().legacy += 1;
                                let reason = paged_err.map_or_else(
                                    || "<unexpected: legacy fallback without paged refusal>"
                                        .to_owned(),
                                    |err| refusal_reason(&err),
                                );
                                *local_refusals.entry(reason).or_default() += 1;
                            }
                            (Err(err), _) => {
                                local_stages
                                    .entry(*fallback_stage)
                                    .or_default()
                                    .failed_both += 1;
                                *local_failed_both.entry(refusal_reason(&err)).or_default() += 1;
                            }
                        }
                        let finished = done.fetch_add(1, Ordering::Relaxed) + 1;
                        if finished.is_multiple_of(2500) || finished == total_jobs {
                            eprintln!(
                                "paged coverage progress: {finished}/{total_jobs} ({:.1?})",
                                started.elapsed()
                            );
                        }
                    }

                    let mut g_stages = merged_stages.lock().unwrap();
                    for (k, v) in local_stages {
                        let entry = g_stages.entry(k).or_default();
                        entry.paged += v.paged;
                        entry.legacy += v.legacy;
                        entry.failed_both += v.failed_both;
                    }
                    let mut g_refusals = merged_refusals.lock().unwrap();
                    for (k, v) in local_refusals {
                        *g_refusals.entry(k).or_default() += v;
                    }
                    let mut g_failed = merged_failed_both.lock().unwrap();
                    for (k, v) in local_failed_both {
                        *g_failed.entry(k).or_default() += v;
                    }
                });
            }
        });

        let elapsed = started.elapsed();
        let stages = merged_stages.into_inner().unwrap();
        let refusals = merged_refusals.into_inner().unwrap();
        let failed_both = merged_failed_both.into_inner().unwrap();

        let mut total = StageOutcome::default();
        for v in stages.values() {
            total.paged += v.paged;
            total.legacy += v.legacy;
            total.failed_both += v.failed_both;
        }
        let pct = |n: usize, d: usize| -> f64 {
            if d == 0 {
                0.0
            } else {
                100.0 * (n as f64) / (d as f64)
            }
        };

        println!("=== shaders.rpf paged coverage ({}) ===", path.display());
        println!(
            "elapsed={:.2?} threads={} sources={} corrupt={} containers={} with_dxil={} dup_dxil={} unique_dxil={}",
            elapsed,
            threads,
            sources_count,
            corrupt_records,
            containers,
            with_dxil,
            duplicate_dxil,
            jobs.len()
        );
        println!(
            "native_programs={} multi_program_containers={} native_errors={} native_stages={:?}",
            native_programs_total, multi_program_containers, native_errors, native_stages
        );
        println!();
        println!(
            "TOTAL ({} unique DXIL containers): paged={} ({:.2}%)  fell_back_legacy={} ({:.2}%)  failed_both={} ({:.2}%)",
            total.total(),
            total.paged,
            pct(total.paged, total.total()),
            total.legacy,
            pct(total.legacy, total.total()),
            total.failed_both,
            pct(total.failed_both, total.total()),
        );
        println!();
        println!("PER STAGE:");
        println!(
            "  {:<6}  {:>8}  {:>8}  {:>8}  {:>8}  {:>7}",
            "stage", "total", "paged", "legacy", "failed", "paged%"
        );
        let reported_stages = [
            HwStage::Vs,
            HwStage::Ps,
            HwStage::Cs,
            HwStage::Ms,
            HwStage::Gs,
            HwStage::Es,
        ];
        for stg in reported_stages {
            let s = stages.get(&Some(stg)).copied().unwrap_or_default();
            println!(
                "  {:<6}  {:>8}  {:>8}  {:>8}  {:>8}  {:>6.2}%",
                format!("{stg:?}"),
                s.total(),
                s.paged,
                s.legacy,
                s.failed_both,
                pct(s.paged, s.total())
            );
        }
        for (stg, s) in &stages {
            if stg.is_none_or(|st| !reported_stages.contains(&st)) {
                let name = stg.map_or_else(|| "None".to_owned(), |st| format!("{st:?}"));
                println!(
                    "  {:<6}  {:>8}  {:>8}  {:>8}  {:>8}  {:>6.2}%",
                    name,
                    s.total(),
                    s.paged,
                    s.legacy,
                    s.failed_both,
                    pct(s.paged, s.total())
                );
            }
        }
        println!();

        let mut sorted_refusals: Vec<_> = refusals.iter().collect();
        sorted_refusals.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        println!(
            "TOP 20 PAGED REFUSAL REASONS (across {} legacy fallbacks, {} distinct reasons):",
            total.legacy,
            sorted_refusals.len()
        );
        for (idx, (reason, count)) in sorted_refusals.iter().take(20).enumerate() {
            println!(
                "  {:>2}. {:>7} ({:>5.2}%)  {}",
                idx + 1,
                count,
                pct(**count, total.legacy),
                reason
            );
        }

        if !failed_both.is_empty() {
            println!();
            let mut sorted_failed: Vec<_> = failed_both.iter().collect();
            sorted_failed.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
            println!(
                "FAILED BOTH REASONS ({} total, {} distinct):",
                total.failed_both,
                sorted_failed.len()
            );
            for (idx, (reason, count)) in sorted_failed.iter().take(10).enumerate() {
                println!("  {:>2}. {:>7}  {}", idx + 1, count, reason);
            }
        }
    }
}
