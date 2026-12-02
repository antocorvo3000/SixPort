//! Counts of a module's instructions by kind (a diagnostic): what a
//! translated program costs before the driver's compiler sees it.
//!
//! `VICTORY_SHADER_CENSUS` (any value) turns the counting on; the counts of
//! the module a thread wrote last are read with [`take`]. The `translate`
//! command writes them as a table (see `apps/victory/src/translate.rs`).

use super::{Bin, Cast, Module, Op, Tag, TypeDef};
use crate::dxbc::{Container, FourCC};
use crate::dxil::DxilProgram;
use std::cell::RefCell;

/// The kinds, in the order of [`Census::counts`].
pub const KINDS: [&str; 26] = [
    "total",
    "arith",
    "math_call",
    "bitcast",
    "cast",
    "select",
    "guard_select",
    "phi",
    "extract",
    "buffer_load",
    "cbuffer_load",
    "texture_read",
    "lds_load",
    "buffer_store",
    "lds_store",
    "atomic",
    "handle",
    "annotate",
    "dimensions",
    "barrier",
    "wave_op",
    "io_other",
    "gep",
    "clamp",
    "loop_counter",
    "blocks",
];

/// Instruction counts of one written module, by [`KINDS`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Census {
    pub counts: [u32; KINDS.len()],
    pub categories: [u32; CATEGORIES.len()],
    pub cost: [u32; CATEGORIES.len()],
    pub raw_loads: u32,
    pub raw_payload_loads: u32,
    pub nonuniform_handles: u32,
    pub terminators: u32,
    /// Emitted directory loads, level-2 loads, and data operations by access.
    pub page_ops: [[u32; 3]; PAGE_ACCESS_KINDS.len()],
}

/// Lowering sites, in the order of the category counters.
#[repr(usize)]
#[derive(Debug, Clone, Copy)]
pub(in crate::emit) enum Category {
    Descriptor,
    UserData,
    ViewAddress,
    MemoryDirectory,
    ViewStride,
    Bounds,
    Waterfall,
    ScalarAlu,
    WideAddress,
    Exec,
    Lds,
    ImageFormat,
    BufferFormat,
    CbvComponent,
    RawPayload,
    LoopLimit,
    PageDescriptor,
    PageScalar,
    PageScalarBuffer,
    PageVectorLoad,
    PageVectorStore,
    PageTypedLoad,
    PageTypedStore,
    PageAtomic,
}

pub const CATEGORIES: [&str; Category::PageAtomic as usize + 1] = [
    "descriptor", "user_data", "view_address", "memory_directory", "view_stride",
    "bounds", "waterfall", "scalar_alu", "wide_address", "exec", "lds",
    "image_format", "buffer_format", "cbv_component", "raw_payload", "loop_limit",
    "page_descriptor", "page_scalar", "page_scalar_buffer", "page_vector_load",
    "page_vector_store", "page_typed_load", "page_typed_store", "page_atomic",
];

pub const PAGE_ACCESS_KINDS: [&str; 8] = [
    "descriptor",
    "scalar",
    "scalar buffer",
    "vector load",
    "vector store",
    "typed load",
    "typed store",
    "atomic",
];

impl Census {
    fn add(&mut self, category: Category, weight: u32) {
        self.categories[category as usize] += 1;
        self.cost[category as usize] += weight;
    }
}

thread_local! {
    /// The modules this thread wrote since the last [`take`]: the length and
    /// a hash of each one's bitcode, with its counts (a program may be
    /// emitted in several forms before one is kept).
    static WRITTEN: RefCell<Vec<(usize, u64, Census)>> = const { RefCell::new(Vec::new()) };
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Whether modules are counted (`VICTORY_SHADER_CENSUS` set).
pub fn enabled() -> bool {
    #[cfg(test)]
    if TEST_ENABLED.get() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADER_CENSUS").is_some())
}

#[cfg(test)]
thread_local! {
    static TEST_ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(in crate::emit) fn with_census<T>(emit: impl FnOnce() -> T) -> T {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_ENABLED.set(self.0);
        }
    }
    let _reset = Reset(TEST_ENABLED.replace(true));
    emit()
}

/// The counts of the module whose bitcode the container `dxil` holds, if
/// this thread wrote it since the last call (which forgets the others).
pub fn take(dxil: &[u8]) -> Option<Census> {
    let written = WRITTEN.with(|l| std::mem::take(&mut *l.borrow_mut()));
    let container = Container::parse(dxil).ok()?;
    let bitcode = DxilProgram::parse(container.part(FourCC::DXIL)?.data).ok()?.bitcode;
    let hash = fnv(bitcode);
    written
        .into_iter()
        .rev()
        .find(|(len, candidate, _)| bitcode.len() == *len && hash == *candidate)
        .map(|w| w.2)
}

/// Counts `m`, whose written form is `bitcode`, and keeps the result for
/// [`take`].
pub(crate) fn note(m: &Module, bitcode: &[u8]) {
    if !enabled() {
        return;
    }
    let c = m.census();
    WRITTEN.with(|l| l.borrow_mut().push((bitcode.len(), fnv(bitcode), c)));
}

fn kind(name: &str) -> usize {
    let n = name.strip_prefix("dx.op.").unwrap_or(name);
    let n = n.split('.').next().unwrap_or(n);
    let k = |s: &str| KINDS.iter().position(|k| *k == s).expect("kind");
    match n {
        "unary" | "binary" | "tertiary" | "unaryBits" | "legacyF16ToF32" | "legacyF32ToF16"
        | "isSpecialFloat" | "dot2" | "dot3" | "dot4" | "quaternary" => k("math_call"),
        "bufferLoad" | "rawBufferLoad" => k("buffer_load"),
        "cbufferLoadLegacy" | "cbufferLoad" => k("cbuffer_load"),
        "bufferStore" | "rawBufferStore" | "textureStore" => k("buffer_store"),
        "atomicBinOp" | "atomicCompareExchange" => k("atomic"),
        "createHandle" | "createHandleFromBinding" | "createHandleFromHeap" => k("handle"),
        "annotateHandle" => k("annotate"),
        "getDimensions" => k("dimensions"),
        "barrier" => k("barrier"),
        _ if n.starts_with("wave") || n.starts_with("quad") => k("wave_op"),
        _ if n.starts_with("textureLoad")
            || n.starts_with("sample")
            || n.starts_with("textureGather")
            || n.starts_with("calculateLOD") =>
        {
            k("texture_read")
        }
        _ => k("io_other"),
    }
}

impl Module {
    pub(in crate::emit) fn set_census_category(
        &mut self,
        category: Option<Category>,
    ) -> Option<Category> {
        std::mem::replace(&mut self.census_category, category)
    }

    /// The instructions [`Module::write`] writes, by kind.
    pub(crate) fn census(&self) -> Census {
        let k = |s: &str| KINDS.iter().position(|k| *k == s).expect("kind");
        let call_kind: Vec<usize> = self.funcs.iter().map(|f| kind(&f.name)).collect();
        let live = self.live();
        // The blocks `write` lays out: those reached from the entry.
        let mut seen = vec![false; self.blocks.len()];
        let mut stack = vec![0usize];
        if !self.blocks.is_empty() {
            seen[0] = true;
        }
        while let Some(b) = stack.pop() {
            for &s in super::successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        let mut c = Census::default();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !seen[b] {
                continue;
            }
            c.counts[k("blocks")] += 1;
            if blk.term.is_some() {
                c.terminators += 1;
                if let Some(category) = blk.census_term {
                    c.add(category, 1);
                }
            }
            for &i in blk
                .phis
                .iter()
                .filter(|&&i| live[i as usize])
                .chain(&blk.body)
            {
                c.counts[0] += 1;
                let inst = &self.insts[i as usize];
                let op = &inst.op;
                let at = match op {
                    Op::Bin(..) | Op::Cmp(..) => k("arith"),
                    Op::Cast(Cast::Bitcast, _) => k("bitcast"),
                    Op::Cast(..) => k("cast"),
                    Op::Select(..) => k("select"),
                    Op::Extract(..) => k("extract"),
                    Op::Phi(_) => k("phi"),
                    Op::Gep(..) => k("gep"),
                    Op::Load(_) => k("lds_load"),
                    Op::Store(..) => k("lds_store"),
                    Op::AtomicRmw(..) | Op::CmpXchg(..) => k("atomic"),
                    Op::Call(f, _) => call_kind[*f as usize],
                };
                c.counts[at] += 1;
                let category = match self.tags.get(&i) {
                    Some(Tag::Guard) => {
                        c.counts[k("guard_select")] += 1;
                        Some(Category::Exec)
                    }
                    Some(Tag::Clamp) => {
                        c.counts[k("clamp")] += 1;
                        Some(Category::Bounds)
                    }
                    Some(Tag::Counter) => {
                        c.counts[k("loop_counter")] += 1;
                        Some(Category::LoopLimit)
                    }
                    None => self.census_categories.get(&i).copied(),
                };
                let mut raw = false;
                let mut page_table = None;
                if let Op::Call(f, args) = op {
                    let name = self.funcs[*f as usize].name.as_str();
                    raw = name.starts_with("dx.op.rawBufferLoad.");
                    if raw && let Some(&handle) = args.get(1) {
                        page_table = self
                            .page_table_handles
                            .iter()
                            .position(|&h| h == Some(handle));
                    }
                    if name == "dx.op.createHandleFromHeap"
                        && args.get(3).is_some_and(|&v| self.int_value(v) == Some(-1))
                    {
                        c.nonuniform_handles += 1;
                    }
                }
                let category = category.or_else(|| {
                    if raw {
                        Some(Category::RawPayload)
                    } else if matches!(KINDS[at], "handle" | "annotate") {
                        Some(Category::Descriptor)
                    } else {
                        None
                    }
                });
                if raw {
                    c.raw_loads += 1;
                    if page_table.is_none()
                        && !matches!(
                            category,
                            Some(Category::ViewAddress | Category::MemoryDirectory | Category::ViewStride)
                        )
                    {
                        c.raw_payload_loads += 1;
                    }
                }
                if let Some(category) = category {
                    if category as usize >= Category::PageDescriptor as usize
                        && (raw || matches!(KINDS[at], "buffer_store" | "atomic"))
                    {
                        c.page_ops[category as usize - Category::PageDescriptor as usize]
                            [page_table.unwrap_or(2)] += 1;
                    }
                    // Static cost proxy. A branch-free ALU op is one unit.
                    let weight = match KINDS[at] {
                        "barrier" => 16,
                        "buffer_load" | "buffer_store" | "cbuffer_load" | "dimensions"
                        | "texture_read" | "atomic" => 8,
                        "lds_load" | "lds_store" | "wave_op" => 4,
                        "handle" => 2,
                        _ if matches!(op, Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, ..))
                            || matches!(self.types[inst.ty.0 as usize], TypeDef::Int(64)) => 2,
                        _ => 1,
                    };
                    c.add(category, weight);
                }
            }
        }
        c
    }
}
