//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`EXTRA_EXT_FOLD`]: opt-in extended algebraic, bitwise, shift,
//!   power-of-two strength reduction, compare/select folds, and canonical
//!   comparison reuse and branch facts (`VICTORY_SHADER_OPT_EXTRA` bit 0).
//! - [`EXTRA_MEM_FWD`]: opt-in alias-aware private-global forwarding,
//!   non-aliasing shared-memory (LDS) load reuse (without store-to-load
//!   forwarding across lanes), and overwritten-store elimination (bit 1).
//! - [`EXTRA_BARRIERS`]: opt-in intra-block adjacent covered and bounded
//!   read-after-read `dx.op.barrier` elimination (bit 2).
//! - [`EXTRA_FAST`]: opt-in LLVM fast-math flags on 32-bit float binary ops
//!   in `bitcode.rs` (`nsz | arcp` by default, bit 3).
//!
//! Which base passes run is `emit::shader_opt()` (`VICTORY_SHADER_OPT`), and
//! extra passes run per `emit::shader_opt_extra()` (`VICTORY_SHADER_OPT_EXTRA`);
//! both are part of the translation and so of the shader cache's key.

use std::collections::HashMap;

use super::{
    Attr, Bin, Cast, Const, Func, MdDef, Module, Op, Term, Ty, TypeDef, V, for_each_operand, pred,
    successors,
};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST;

/// Opt-in extended algebraic, bitwise, shift, compare/select folds, and
/// canonical comparison reuse and branch facts (`VICTORY_SHADER_OPT_EXTRA`).
pub const EXTRA_EXT_FOLD: u32 = 1;
/// Opt-in alias-aware private-global forwarding, shared-memory load reuse,
/// and overwritten-store elimination (`VICTORY_SHADER_OPT_EXTRA`).
pub const EXTRA_MEM_FWD: u32 = 2;
/// Opt-in adjacent and read-after-read redundant barrier elimination
/// (`VICTORY_SHADER_OPT_EXTRA`).
pub const EXTRA_BARRIERS: u32 = 4;
/// 32-bit float binary ops carry LLVM fast-math flags in `bitcode.rs`
/// (`VICTORY_SHADER_OPT_EXTRA`).
pub const EXTRA_FAST: u32 = 8;
/// Extra passes over the module.
pub const EXTRA_MODULE: u32 = EXTRA_EXT_FOLD | EXTRA_MEM_FWD | EXTRA_BARRIERS;
/// Every bit accepted by `VICTORY_SHADER_OPT_EXTRA`.
pub const EXTRA_ALL: u32 = EXTRA_MODULE | EXTRA_FAST;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
}

/// What makes two instructions without an effect the same value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    Bin(u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    Gep(Ty, V, Vec<V>),
    Load(V),
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// Canonical `(pred, a, b)` for comparison equivalence: symmetric predicates
/// order operands `a <= b`, and greater-than predicates flip to less-than by
/// swapping `(a, b)`. Preserves IEEE-754 NaN semantics for every float
/// predicate (ordered stays ordered, unordered stays unordered).
fn canonical_cmp(p: u8, a: V, b: V) -> (u8, V, V) {
    match p {
        pred::EQ
        | pred::NE
        | pred::OEQ
        | pred::UEQ
        | pred::ONE
        | pred::UNE
        | pred::ORD
        | pred::UNO => {
            if b < a {
                (p, b, a)
            } else {
                (p, a, b)
            }
        }
        pred::IUGT => (pred::IULT, b, a),
        pred::IUGE => (pred::IULE, b, a),
        pred::SGT => (pred::SLT, b, a),
        pred::SGE => (pred::SLE, b, a),
        pred::OGT => (pred::OLT, b, a),
        pred::OGE => (pred::OLE, b, a),
        pred::UGT => (pred::ULT, b, a),
        pred::UGE => (pred::ULE, b, a),
        _ => (p, a, b),
    }
}

/// Memory domain for a pointer traced through GEP chains.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PtrRoot {
    /// Immutable constant global (`init.is_some()`).
    ConstGlobal(u32),
    /// Non-escaping thread-private global (`space == 0`, `init.is_none()`).
    PrivateGlobal(u32),
    /// Non-escaping thread-group shared global (`space == 3`, LDS).
    SharedGlobal(u32),
    /// Escaped global or non-global pointer.
    Unknown,
}

/// Constant canonical scalar-leaf vs dynamic GEP path from a [`PtrRoot`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum PtrPath {
    /// Canonical in-bounds root-to-scalar-leaf path with its exact leaf type.
    Const(Ty, Vec<u64>),
    Dynamic,
}

/// Fine-grained classification of `Effect::Writes` `dx.op.*` calls for
/// non-aliasing tracking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WriteKind {
    /// Stage output sinks (`storeOutput*`, `emitIndices`, etc.): never alias
    /// buffers, textures, LDS, private memory, or wave lanes.
    OutputOnly,
    /// Resource buffer/texture stores and atomics: invalidate DXIL resource
    /// reads, never alias LDS, non-escaping private memory, or wave lanes.
    ResourceMemory,
    /// `dx.op.barrier`: synchronises shared/UAV memory according to mode bits;
    /// never aliases non-escaping thread-private memory.
    Barrier,
    /// `dx.op.discard` or any unrecognised side-effecting call.
    All,
}

fn write_kind(f: &Func) -> WriteKind {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    if name == "barrier" {
        WriteKind::Barrier
    } else if name.starts_with("storeOutput")
        || name.starts_with("storeVertexOutput")
        || name.starts_with("storePrimitiveOutput")
        || matches!(
            name,
            "emitIndices" | "setMeshOutputCounts" | "emitStream" | "cutStream"
        )
    {
        WriteKind::OutputOnly
    } else if name.starts_with("bufferStore")
        || name.starts_with("rawBufferStore")
        || name.starts_with("textureStore")
        || name.starts_with("atomicBinOp")
        || name.starts_with("atomicCompareExchange")
    {
        WriteKind::ResourceMemory
    } else {
        WriteKind::All
    }
}

/// Tracked values of non-escaping thread-private globals (`space == 0`).
#[derive(Default, Clone)]
struct PrivateVals {
    const_vals: HashMap<(u32, Vec<u64>), V>,
    dyn_vals: HashMap<(u32, V, Ty), V>,
}

/// Intra-block `dx.op.barrier` tracking for [`EXTRA_BARRIERS`]: eliminates both
/// immediately adjacent covered barriers and read-after-read barriers between
/// non-escaping LDS (`space == 3`) loads when bounded on the left by a covering
/// group+TGSM barrier (`mode & 9 == 9`) and on the right by either a covering
/// group+TGSM barrier or `Term::Ret` (when `mid_mode` has no UAV fence bits),
/// with no intervening stores, atomics, resource/wave calls, or branches.
#[derive(Default)]
struct BarrierState {
    /// Mode of the last barrier when no memory or lane op has run since it.
    adj: Option<u64>,
    rar: RarState,
}

#[derive(Default, Clone, Copy)]
enum RarState {
    #[default]
    None,
    /// Saw `B_anchor(anchor_mode)` with `(anchor_mode & 9) == 9`.
    AfterAnchor {
        anchor_mode: u64,
        saw_lds_load: bool,
    },
    /// Saw `B_anchor -> [>=1 LDS load] -> B_mid(mid_mode)` at `kept[mid_pos]`.
    AfterMid {
        anchor_mode: u64,
        mid_mode: u64,
        mid_pos: usize,
        saw_lds_load: bool,
    },
    /// Saw `B_anchor -> [>=1 LDS load] -> B_mid -> [>=1 LDS load]` where
    /// `(mid_mode & 1) != 0` and `mid_mode` has no UAV fence bits, followed
    /// only by non-atomic UAV or stage-output stores; drops `B_mid` if the
    /// block terminates in `Term::Ret`.
    TailBeforeRet {
        mid_pos: usize,
    },
}

impl BarrierState {
    fn reset(&mut self) {
        self.adj = None;
        self.rar = RarState::None;
    }

    fn on_load(&mut self, root: PtrRoot) {
        self.adj = None;
        match root {
            PtrRoot::ConstGlobal(_) | PtrRoot::PrivateGlobal(_) => {}
            PtrRoot::SharedGlobal(_) => match &mut self.rar {
                RarState::AfterAnchor { saw_lds_load, .. }
                | RarState::AfterMid { saw_lds_load, .. } => *saw_lds_load = true,
                RarState::TailBeforeRet { .. } | RarState::None => {}
            },
            PtrRoot::Unknown => self.rar = RarState::None,
        }
    }

    fn on_non_lds_sink_store(&mut self) {
        self.adj = None;
        self.rar = match self.rar {
            RarState::AfterMid {
                mid_mode,
                mid_pos,
                saw_lds_load: true,
                ..
            } if (mid_mode & 1) != 0 && mid_mode & !(1 | 8) == 0 => {
                RarState::TailBeforeRet { mid_pos }
            }
            RarState::TailBeforeRet { mid_pos } => RarState::TailBeforeRet { mid_pos },
            _ => RarState::None,
        };
    }

    /// Processes a void `dx.op.barrier` call with optional constant `mode`.
    /// Returns `true` if this barrier itself is redundant (adjacent covered)
    /// and should be skipped; marks any dropped earlier read-after-read
    /// barrier in `kept` as `u32::MAX`.
    fn on_barrier(
        &mut self,
        mode: Option<u64>,
        kept: &mut [u32],
        dropped_kept: &mut bool,
        changed: &mut bool,
    ) -> bool {
        if let (Some(prev), Some(m)) = (self.adj, mode)
            && (prev & m) == m
        {
            *changed = true;
            return true;
        }
        if let Some(m) = mode {
            let next_pos = kept.len();
            self.rar = match self.rar {
                RarState::AfterAnchor {
                    anchor_mode,
                    saw_lds_load: true,
                } if (m & 9) != 0 && (anchor_mode & m) == m => RarState::AfterMid {
                    anchor_mode,
                    mid_mode: m,
                    mid_pos: next_pos,
                    saw_lds_load: false,
                },
                RarState::AfterMid {
                    anchor_mode,
                    mid_mode,
                    mid_pos,
                    saw_lds_load: true,
                } => {
                    if (m & 9) == 9 && (m & mid_mode) == mid_mode {
                        kept[mid_pos] = u32::MAX;
                        *dropped_kept = true;
                        *changed = true;
                        if (anchor_mode & m) == m {
                            RarState::AfterMid {
                                anchor_mode,
                                mid_mode: m,
                                mid_pos: next_pos,
                                saw_lds_load: false,
                            }
                        } else {
                            RarState::AfterAnchor {
                                anchor_mode: m,
                                saw_lds_load: false,
                            }
                        }
                    } else if (mid_mode & 9) == 9
                        && (m & 9) != 0
                        && (mid_mode & m) == m
                    {
                        RarState::AfterMid {
                            anchor_mode: mid_mode,
                            mid_mode: m,
                            mid_pos: next_pos,
                            saw_lds_load: false,
                        }
                    } else if (m & 9) == 9 {
                        RarState::AfterAnchor {
                            anchor_mode: m,
                            saw_lds_load: false,
                        }
                    } else {
                        RarState::None
                    }
                }
                _ if (m & 9) == 9 => RarState::AfterAnchor {
                    anchor_mode: m,
                    saw_lds_load: false,
                },
                _ => RarState::None,
            };
            self.adj = Some(m);
        } else {
            self.reset();
        }
        false
    }

    fn on_ret(&self, kept: &mut [u32], dropped_kept: &mut bool, changed: &mut bool) {
        match self.rar {
            RarState::AfterMid {
                mid_mode,
                mid_pos,
                saw_lds_load: true,
                ..
            } if (mid_mode & 1) != 0 && mid_mode & !(1 | 8) == 0 => {
                kept[mid_pos] = u32::MAX;
                *dropped_kept = true;
                *changed = true;
            }
            RarState::TailBeforeRet { mid_pos } => {
                kept[mid_pos] = u32::MAX;
                *dropped_kept = true;
                *changed = true;
            }
            _ => {}
        }
    }
}

/// What holds in the block being walked: values that are a known bit there,
/// and comparisons (by their operands) with a known outcome.
#[derive(Default)]
struct Facts {
    bits: HashMap<V, bool>,
    compares: HashMap<(u8, V, V), bool>,
}

/// The facts a block added, to forget when its part of the tree is done.
#[derive(Default)]
struct Learned {
    bits: Vec<V>,
    compares: Vec<(u8, V, V)>,
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct OptCtx {
    pub wave_size: Option<u32>,
    pub threads: Option<[u32; 3]>,
    pub writes_guest_memory: bool,
}

#[derive(Debug, Clone, Copy, Default)]
struct OptFlags {
    host_tables: bool,
    licm: bool,
    narrow64_bits: bool,
    exact_lower: bool,
    dead_lds_barriers: bool,
    readonly_loads: bool,
}

impl OptFlags {
    fn from_env() -> Self {
        Self {
            host_tables: crate::emit::opt_host_tables_pure_on(),
            licm: crate::emit::opt_licm_on(),
            narrow64_bits: crate::emit::opt_narrow64_bits_on(),
            exact_lower: crate::emit::opt_exact_lower_on(),
            dead_lds_barriers: crate::emit::opt_dead_lds_barriers_on(),
            readonly_loads: crate::emit::opt_readonly_loads_on(),
        }
    }
}

impl Module {
    /// Prove implication between predicates built from shared boolean values.
    /// The depth limit bounds the work on unrelated expressions.
    fn condition_implies(&self, a: V, b: V, depth: u32) -> bool {
        if a == b || self.int_k(a) == Some((1, 0)) || self.int_k(b) == Some((1, 1)) {
            return true;
        }
        if depth == 0 {
            return false;
        }
        if let V::Inst(i) = a
            && let Op::Bin(Bin::And, x, y) = self.insts[i as usize].op
            && (self.condition_implies(x, b, depth - 1)
                || self.condition_implies(y, b, depth - 1))
        {
            return true;
        }
        if let V::Inst(i) = b
            && let Op::Bin(Bin::Or, x, y) = self.insts[i as usize].op
        {
            return self.condition_implies(a, x, depth - 1)
                || self.condition_implies(a, y, depth - 1);
        }
        false
    }

    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    #[cfg(test)]
    pub(crate) fn optimise(&mut self, passes: u32) {
        self.optimise_extra(passes, 0);
    }

    /// Runs the base clean-up passes in `passes` plus opt-in `extra` passes
    /// ([`EXTRA_EXT_FOLD`], [`EXTRA_MEM_FWD`], [`EXTRA_BARRIERS`]).
    #[cfg(test)]
    pub(crate) fn optimise_extra(&mut self, passes: u32, extra: u32) {
        self.optimise_with_ctx(passes, extra, OptCtx::default());
    }

    pub(crate) fn optimise_with_ctx(&mut self, passes: u32, extra: u32, ctx: OptCtx) {
        self.optimise_with_flags(passes, extra, OptFlags::from_env(), ctx);
    }

    #[cfg(test)]
    fn optimise_with(
        &mut self,
        passes: u32,
        extra: u32,
        host_tables: bool,
        licm: bool,
        narrow64_bits: bool,
    ) {
        self.optimise_with_flags(
            passes,
            extra,
            OptFlags {
                host_tables,
                licm,
                narrow64_bits,
                exact_lower: false,
                dead_lds_barriers: false,
                readonly_loads: false,
            },
            OptCtx::default(),
        );
    }

    fn optimise_with_flags(
        &mut self,
        passes: u32,
        extra: u32,
        flags: OptFlags,
        ctx: OptCtx,
    ) {
        let extra = extra & EXTRA_MODULE;
        let has_fold = passes & FOLD != 0 || extra & EXTRA_EXT_FOLD != 0;
        if passes & (FOLD | REUSE | FACTS | LOADS) != 0 || extra != 0 {
            if flags.narrow64_bits && passes & DEAD != 0 {
                self.drop_dead_insts();
            }
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            for _ in 0..4 {
                let mut changed = self.merge_with_flags(passes, extra, flags, ctx);
                if flags.narrow64_bits && has_fold && self.narrow64_truncs() {
                    changed = true;
                }
                if has_fold {
                    changed |= self.prune();
                }
                if flags.exact_lower && has_fold && self.simplify_empty_blocks() {
                    changed = true;
                }
                if flags.licm && passes & REUSE != 0 && self.hoist_loops_with(flags, ctx) {
                    changed = true;
                }
                if flags.narrow64_bits && passes & DEAD != 0 && changed {
                    self.drop_dead_insts();
                }
                if !changed {
                    break;
                }
            }
        }
        if passes & DEAD != 0 {
            self.drop_dead();
            if flags.dead_lds_barriers {
                let mut cleaned = self.drop_dead_lds_stores(ctx.threads);
                cleaned |= self.drop_orphaned_tgsm_barriers();
                if cleaned {
                    self.drop_dead();
                }
            }
            if extra & EXTRA_BARRIERS != 0 {
                // `drop_dead` can remove dead LDS loads between two barriers
                // (e.g. unused wave64 ballot exchanges), leaving literal
                // back-to-back `dx.op.barrier` calls. Collapse adjacent covered
                // barriers without re-running read-after-read coalescing.
                self.drop_adjacent_barriers();
            }
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    #[allow(clippy::too_many_arguments)]
    fn learn(
        &self,
        repl: &[Option<V>],
        v: V,
        holds: bool,
        facts: &mut Facts,
        learned: &mut Learned,
        depth: u32,
        ext_fold: bool,
    ) {
        let v = if ext_fold { resolve(repl, v) } else { v };
        let V::Inst(i) = v else { return };
        if facts.bits.contains_key(&v) {
            return;
        }
        facts.bits.insert(v, holds);
        learned.bits.push(v);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(repl, a, true, facts, learned, depth - 1, ext_fold);
                self.learn(repl, b, true, facts, learned, depth - 1, ext_fold);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(repl, a, false, facts, learned, depth - 1, ext_fold);
                self.learn(repl, b, false, facts, learned, depth - 1, ext_fold);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (a, b) = if ext_fold {
                    (resolve(repl, a), resolve(repl, b))
                } else {
                    (a, b)
                };
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(repl, x, holds != (k != 0), facts, learned, depth - 1, ext_fold);
            }
            // The opposite comparison of the same operands (and, under
            // `EXTRA_EXT_FOLD`, canonicalised so flipped operands hit the same entry).
            Op::Cmp(p, a, b) => {
                if ext_fold {
                    let (a, b) = (resolve(repl, a), resolve(repl, b));
                    for (key, val) in [
                        (canonical_cmp(p, a, b), holds),
                        (canonical_cmp(opposite(p), a, b), !holds),
                    ] {
                        if let std::collections::hash_map::Entry::Vacant(e) =
                            facts.compares.entry(key)
                        {
                            e.insert(val);
                            learned.compares.push(key);
                        }
                    }
                } else {
                    let key = (opposite(p), a, b);
                    if let std::collections::hash_map::Entry::Vacant(e) =
                        facts.compares.entry(key)
                    {
                        e.insert(!holds);
                        learned.compares.push(key);
                    }
                }
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub(in crate::emit) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The exact low `bits` of an address, if simple integer arithmetic proves them.
    pub(in crate::emit) fn address_low_bits(&self, v: V, bits: u32, depth: u32) -> Option<u32> {
        if bits == 0 {
            return Some(0);
        }
        let mask = u32::MAX >> (32 - bits);
        if let Some((32, k)) = self.int_k(v) {
            return Some(k as u32 & mask);
        }
        let V::Inst(i) = v else { return None };
        if depth == 0 || self.int_bits(self.insts[i as usize].ty) != Some(32) {
            return None;
        }
        let Op::Bin(op, a, b) = self.insts[i as usize].op else { return None };
        let low = |v, bits| self.address_low_bits(v, bits, depth - 1);
        if op == Bin::Shl {
            let shift = low(b, 32)?;
            if shift >= 32 {
                return None;
            }
            return Some((low(a, bits.saturating_sub(shift))? << shift) & mask);
        }
        let a = low(a, bits);
        let b = low(b, bits);
        Some(match (op, a, b) {
            (Bin::And | Bin::Mul, Some(0), _) | (Bin::And | Bin::Mul, _, Some(0)) => 0,
            (Bin::Or, Some(k), _) | (Bin::Or, _, Some(k)) if k == mask => mask,
            (Bin::Add, Some(a), Some(b)) => a.wrapping_add(b) & mask,
            (Bin::Sub, Some(a), Some(b)) => a.wrapping_sub(b) & mask,
            (Bin::Mul, Some(a), Some(b)) => a.wrapping_mul(b) & mask,
            (Bin::And, Some(a), Some(b)) => a & b,
            (Bin::Or, Some(a), Some(b)) => a | b,
            (Bin::Xor, Some(a), Some(b)) => a ^ b,
            _ => return None,
        })
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// If `v` is `xor(x, true)` or `xor(true, x)` on `i1`, returns `Some(x)`.
    fn is_bool_not(&self, v: V) -> Option<V> {
        let V::Inst(j) = v else { return None };
        let inst = &self.insts[j as usize];
        if self.int_bits(inst.ty) != Some(1) {
            return None;
        }
        let Op::Bin(Bin::Xor, a, b) = inst.op else {
            return None;
        };
        match (self.int_k(a), self.int_k(b)) {
            (None, Some((1, 1))) => Some(a),
            (Some((1, 1)), None) => Some(b),
            _ => None,
        }
    }

    /// Simplifies `xor(x, true)` for an `i1` instruction `i`: returns a direct
    /// replacement value when possible, or rewrites `self.insts[i].op` in place
    /// to an inverted comparison or `xor(x, true)`.
    fn negate_bool_in_place(&mut self, i: u32, x: V, changed: &mut bool) -> Option<V> {
        if let Some((1, k)) = self.int_k(x) {
            return Some(self.bool(k == 0));
        }
        if let Some(orig) = self.is_bool_not(x) {
            return Some(orig);
        }
        if let V::Inst(j) = x
            && let Op::Cmp(p, a, b) = self.insts[j as usize].op
            && (p <= pred::TRUE || (pred::EQ..=pred::SLE).contains(&p))
        {
            let opp = opposite(p);
            if opp == pred::FALSE {
                return Some(self.bool(false));
            }
            if opp == pred::TRUE {
                return Some(self.bool(true));
            }
            // Never emit `fcmp one` (`pred::ONE`): the AMD D3D12 driver
            // treats it as `une`.
            if opp != pred::ONE {
                self.insts[i as usize].op = Op::Cmp(opp, a, b);
                *changed = true;
                return None;
            }
        }
        let yes = self.bool(true);
        let already = matches!(
            self.insts[i as usize].op,
            Op::Bin(Bin::Xor, a, b) if (a == x && b == yes) || (a == yes && b == x)
        );
        if !already {
            self.insts[i as usize].op = Op::Bin(Bin::Xor, x, yes);
            *changed = true;
        }
        None
    }

    /// If `v` is an integer instruction of form `(x op c)` (with either operand
    /// order for commutative `op`), returns `Some((x, c))`.
    fn bin_with_const(&self, v: V, want: Bin) -> Option<(V, u64)> {
        let V::Inst(j) = v else { return None };
        let Op::Bin(op, a, b) = self.insts[j as usize].op else {
            return None;
        };
        if op != want {
            return None;
        }
        match (self.int_k(a), self.int_k(b)) {
            (None, Some((_, k))) => Some((a, k)),
            (Some((_, k)), None)
                if matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor) =>
            {
                Some((b, k))
            }
            _ => None,
        }
    }

    /// If `v` is a two-valued integer driven by an `i1` condition `c`, returns
    /// `(c, value_when_true, value_when_false)` masked to `bits`.
    fn two_valued_int(&self, v: V, bits: u32) -> Option<(V, u64, u64)> {
        if bits == 1 && self.int_k(v).is_none() {
            return Some((v, 1, 0));
        }
        let V::Inst(j) = v else { return None };
        match self.insts[j as usize].op {
            Op::Select(c, t, f) => {
                let (_, k1) = self.int_k(t)?;
                let (_, k2) = self.int_k(f)?;
                Some((c, k1, k2))
            }
            Op::Cast(Cast::ZExt, b) if self.int_bits(self.type_of(b)) == Some(1) => {
                Some((b, 1, 0))
            }
            Op::Cast(Cast::SExt, b) if self.int_bits(self.type_of(b)) == Some(1) => {
                Some((b, mask(bits), 0))
            }
            _ => None,
        }
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so). When `ext_fold` is false, runs only the base
    /// [`FOLD`] rules so default output stays byte-identical.
    fn simplify(&mut self, i: u32, ext_fold: bool, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // (or signed MIN / -1) have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::SDiv
                            if ext_fold
                                && y != 0
                                && !(signed(bits, y) == -1 && x == (1u64 << (bits - 1))) =>
                        {
                            (signed(bits, x) / signed(bits, y)) as u64
                        }
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => return Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => return Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => return Some(a),
                    (Bin::SDiv, _, Some(1)) if ext_fold && bits > 1 => return Some(a),
                    (Bin::Mul, Some(1), _) => return Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => return Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => return Some(a),
                    (Bin::URem, _, Some(1)) if ext_fold => return Some(self.k(ty, bits, 0)),
                    (Bin::And, _, Some(m)) if m == all => return Some(a),
                    (Bin::And, Some(m), _) if m == all => return Some(b),
                    (Bin::Or, _, Some(m)) if m == all => return Some(b),
                    (Bin::Or, Some(m), _) if m == all => return Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => return Some(a),
                    (Bin::Sub | Bin::Xor, _, _) if ext_fold && a == b => {
                        return Some(self.k(ty, bits, 0));
                    }
                    _ => {}
                }
                if !ext_fold {
                    return None;
                }
                // Extended algebraic, bitwise, shift-mask, and power-of-two strength reduction.
                match op {
                    Bin::Xor => {
                        if bits == 1 {
                            match (ka, kb) {
                                (None, Some(1)) => return self.negate_bool_in_place(i, a, changed),
                                (Some(1), None) => return self.negate_bool_in_place(i, b, changed),
                                _ => {}
                            }
                        }
                        let const_pair = match (ka, kb) {
                            (None, Some(c2)) => Some((a, c2)),
                            (Some(c2), None) => Some((b, c2)),
                            _ => None,
                        };
                        if let Some((other, c2)) = const_pair
                            && let Some((x, c1)) = self.bin_with_const(other, Bin::Xor)
                        {
                            let c = (c1 ^ c2) & all;
                            if c == 0 {
                                return Some(x);
                            }
                            let ck = self.k(ty, bits, c);
                            self.insts[i as usize].op = Op::Bin(Bin::Xor, x, ck);
                            *changed = true;
                            return None;
                        }
                        // `(x ^ y) ^ y => x` and symmetric forms.
                        if let V::Inst(j) = a
                            && let Op::Bin(Bin::Xor, x, y) = self.insts[j as usize].op
                        {
                            if y == b {
                                return Some(x);
                            }
                            if x == b {
                                return Some(y);
                            }
                        }
                        if let V::Inst(j) = b
                            && let Op::Bin(Bin::Xor, x, y) = self.insts[j as usize].op
                        {
                            if y == a {
                                return Some(x);
                            }
                            if x == a {
                                return Some(y);
                            }
                        }
                        None
                    }
                    Bin::Add => {
                        let const_pair = match (ka, kb) {
                            (None, Some(c2)) => Some((a, c2)),
                            (Some(c2), None) => Some((b, c2)),
                            _ => None,
                        };
                        if let Some((other, c2)) = const_pair {
                            if let Some((x, c1)) = self.bin_with_const(other, Bin::Add) {
                                let c = c1.wrapping_add(c2) & all;
                                if c == 0 {
                                    return Some(x);
                                }
                                let ck = self.k(ty, bits, c);
                                self.insts[i as usize].op = Op::Bin(Bin::Add, x, ck);
                                *changed = true;
                                return None;
                            }
                            if let Some((x, c1)) = self.bin_with_const(other, Bin::Sub) {
                                let d = c2.wrapping_sub(c1) & all;
                                if d == 0 {
                                    return Some(x);
                                }
                                let dk = self.k(ty, bits, d);
                                self.insts[i as usize].op = Op::Bin(Bin::Add, x, dk);
                                *changed = true;
                                return None;
                            }
                        }
                        // `(x - y) + y => x` and `y + (x - y) => x`.
                        if let V::Inst(j) = a
                            && let Op::Bin(Bin::Sub, x, y) = self.insts[j as usize].op
                            && y == b
                        {
                            return Some(x);
                        }
                        if let V::Inst(j) = b
                            && let Op::Bin(Bin::Sub, x, y) = self.insts[j as usize].op
                            && y == a
                        {
                            return Some(x);
                        }
                        None
                    }
                    Bin::Sub => {
                        if let Some(c2) = kb {
                            if let Some((x, c1)) = self.bin_with_const(a, Bin::Sub) {
                                let c = c1.wrapping_add(c2) & all;
                                if c == 0 {
                                    return Some(x);
                                }
                                let ck = self.k(ty, bits, c);
                                self.insts[i as usize].op = Op::Bin(Bin::Sub, x, ck);
                                *changed = true;
                                return None;
                            }
                            if let Some((x, c1)) = self.bin_with_const(a, Bin::Add) {
                                let d = c1.wrapping_sub(c2) & all;
                                if d == 0 {
                                    return Some(x);
                                }
                                let dk = self.k(ty, bits, d);
                                self.insts[i as usize].op = Op::Bin(Bin::Add, x, dk);
                                *changed = true;
                                return None;
                            }
                        }
                        // `(x + y) - y => x` and `(y + x) - y => x`.
                        if let V::Inst(j) = a
                            && let Op::Bin(Bin::Add, x, y) = self.insts[j as usize].op
                        {
                            if y == b {
                                return Some(x);
                            }
                            if x == b {
                                return Some(y);
                            }
                        }
                        None
                    }
                    Bin::And => {
                        let const_pair = match (ka, kb) {
                            (None, Some(c2)) => Some((a, c2)),
                            (Some(c2), None) => Some((b, c2)),
                            _ => None,
                        };
                        if let Some((other, c2)) = const_pair {
                            if let Some((x, c1)) = self.bin_with_const(other, Bin::And) {
                                let c = c1 & c2;
                                if c == 0 {
                                    return Some(self.k(ty, bits, 0));
                                }
                                if c == c1 {
                                    return Some(other);
                                }
                                let ck = self.k(ty, bits, c);
                                self.insts[i as usize].op = Op::Bin(Bin::And, x, ck);
                                *changed = true;
                                return None;
                            }
                            // `and(zext i1 b, c)` is `zext i1 b` when bit 0 is set, else 0.
                            if let V::Inst(z) = other
                                && let Op::Cast(Cast::ZExt, src) = self.insts[z as usize].op
                                && self.int_bits(self.type_of(src)) == Some(1)
                            {
                                return Some(if c2 & 1 != 0 {
                                    other
                                } else {
                                    self.k(ty, bits, 0)
                                });
                            }
                        }
                        None
                    }
                    Bin::Or => {
                        let const_pair = match (ka, kb) {
                            (None, Some(c2)) => Some((a, c2)),
                            (Some(c2), None) => Some((b, c2)),
                            _ => None,
                        };
                        if let Some((other, c2)) = const_pair
                            && let Some((x, c1)) = self.bin_with_const(other, Bin::Or)
                        {
                            let c = (c1 | c2) & all;
                            if c == all {
                                return Some(self.k(ty, bits, all));
                            }
                            if c == c1 {
                                return Some(other);
                            }
                            let ck = self.k(ty, bits, c);
                            self.insts[i as usize].op = Op::Bin(Bin::Or, x, ck);
                            *changed = true;
                            return None;
                        }
                        None
                    }
                    Bin::Shl | Bin::LShr | Bin::AShr => {
                        if let Some(c2) = kb
                            && c2 < u64::from(bits)
                            && let Some((x, c1)) = self.bin_with_const(a, op)
                            && c1 < u64::from(bits)
                            && let Some(sum) = c1.checked_add(c2)
                        {
                            if sum < u64::from(bits) {
                                let sk = self.k(ty, bits, sum);
                                self.insts[i as usize].op = Op::Bin(op, x, sk);
                                *changed = true;
                                return None;
                            }
                            if matches!(op, Bin::Shl | Bin::LShr) {
                                return Some(self.k(ty, bits, 0));
                            }
                            let max_s = u64::from(bits - 1);
                            if c1 == max_s {
                                return Some(a);
                            }
                            let sk = self.k(ty, bits, max_s);
                            self.insts[i as usize].op = Op::Bin(Bin::AShr, x, sk);
                            *changed = true;
                            return None;
                        }
                        None
                    }
                    Bin::Mul => {
                        let pow2 = match (ka, kb) {
                            (None, Some(c)) if c > 1 && c.is_power_of_two() => Some((a, c)),
                            (Some(c), None) if c > 1 && c.is_power_of_two() => Some((b, c)),
                            _ => None,
                        };
                        if let Some((x, c)) = pow2 {
                            let sh = self.k(ty, bits, u64::from(c.trailing_zeros()));
                            self.insts[i as usize].op = Op::Bin(Bin::Shl, x, sh);
                            *changed = true;
                        }
                        None
                    }
                    Bin::UDiv => {
                        if let Some(c) = kb
                            && c > 1
                            && c.is_power_of_two()
                        {
                            let sh = self.k(ty, bits, u64::from(c.trailing_zeros()));
                            self.insts[i as usize].op = Op::Bin(Bin::LShr, a, sh);
                            *changed = true;
                        }
                        None
                    }
                    Bin::URem => {
                        if let Some(c) = kb
                            && c > 1
                            && c.is_power_of_two()
                        {
                            let m = self.k(ty, bits, c - 1);
                            self.insts[i as usize].op = Op::Bin(Bin::And, a, m);
                            *changed = true;
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                if ext_fold {
                    if p == pred::FALSE {
                        return Some(self.bool(false));
                    }
                    if p == pred::TRUE {
                        return Some(self.bool(true));
                    }
                }
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (Const::Float(x), Const::Float(y)) =
                    (&self.consts[x as usize].1, &self.consts[y as usize].1)
                else {
                    return None;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                if !ext_fold {
                    // A bit widened and tested again is the bit.
                    if p == pred::NE
                        && self.int_k(b).is_some_and(|k| k.1 == 0)
                        && let V::Inst(z) = a
                        && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                        && self.type_of(x) == ty
                    {
                        return Some(x);
                    }
                    return None;
                }
                // Comparing `select(c, k1, k2)`, `zext i1 c`, `sext i1 c`, or
                // `i1` against an integer constant reduces directly to a
                // constant, `c`, or `!c`.
                let reduced = if let Some((bits, k)) = self.int_k(b)
                    && let Some((c, k1, k2)) = self.two_valued_int(a, bits)
                {
                    Some((c, holds(k1, k, bits), holds(k2, k, bits)))
                } else if let Some((bits, k)) = self.int_k(a)
                    && let Some((c, k1, k2)) = self.two_valued_int(b, bits)
                {
                    Some((c, holds(k, k1, bits), holds(k, k2, bits)))
                } else {
                    None
                };
                if let Some((c, wt, wf)) = reduced {
                    return match (wt, wf) {
                        (true, true) => Some(self.bool(true)),
                        (false, false) => Some(self.bool(false)),
                        (true, false) => Some(c),
                        (false, true) => self.negate_bool_in_place(i, c, changed),
                    };
                }
                None
            }
            Op::Select(mut c, mut t, mut f) => {
                let mut inner = false;
                if ext_fold {
                    while let Some(not_c) = self.is_bool_not(c) {
                        c = not_c;
                        std::mem::swap(&mut t, &mut f);
                        inner = true;
                    }
                }
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && (c2 == c || crate::emit::opt_exec_selects_on() && self.condition_implies(c, c2, 3))
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && (c2 == c || crate::emit::opt_exec_selects_on() && self.condition_implies(c2, c, 3))
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1) {
                    if !ext_fold {
                        if self.int_k(t).is_some_and(|k| k.1 == 1)
                            && self.int_k(f).is_some_and(|k| k.1 == 0)
                        {
                            return Some(c);
                        }
                    } else {
                        let (kt, kf) = (self.int_k(t).map(|k| k.1), self.int_k(f).map(|k| k.1));
                        match (kt, kf) {
                            (Some(1), Some(0)) => return Some(c),
                            (Some(0), Some(1)) => return self.negate_bool_in_place(i, c, changed),
                            (Some(1), _) => {
                                if f == c {
                                    return Some(c);
                                }
                                self.insts[i as usize].op = Op::Bin(Bin::Or, c, f);
                                *changed = true;
                                return None;
                            }
                            (_, Some(0)) => {
                                if t == c {
                                    return Some(c);
                                }
                                self.insts[i as usize].op = Op::Bin(Bin::And, c, t);
                                *changed = true;
                                return None;
                            }
                            _ => {}
                        }
                        if t == c {
                            self.insts[i as usize].op = Op::Bin(Bin::Or, c, f);
                            *changed = true;
                            return None;
                        }
                        if f == c {
                            self.insts[i as usize].op = Op::Bin(Bin::And, c, t);
                            *changed = true;
                            return None;
                        }
                    }
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        let V::Const(c) = x else { return None };
                        let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                        match self.consts[c as usize].1 {
                            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                                Some(self.f32(bits as u32))
                            }
                            Const::Float(bits) if self.int_bits(ty) == Some(32) => {
                                Some(self.int_const(ty, i64::from(bits as i32)))
                            }
                            _ => None,
                        }
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Whether `ty` is an indivisible scalar leaf (never a struct/array aggregate).
    fn is_scalar_ty(&self, ty: Ty) -> bool {
        matches!(
            self.types[ty.0 as usize],
            TypeDef::Int(_) | TypeDef::Float | TypeDef::Double | TypeDef::Ptr(..)
        )
    }

    /// Traces pointer `v` through arbitrarily deep GEP chains to its root
    /// global and canonical, provably in-bounds, non-overlapping scalar-leaf
    /// path (or [`PtrPath::Dynamic`] for any dynamic, out-of-bounds, negative,
    /// aggregate, or non-canonical pointer).
    fn trace_ptr(&self, mut v: V, escaped: &[bool]) -> (PtrRoot, PtrPath) {
        let mut hops: Vec<(Ty, Ty, Vec<V>)> = Vec::new();
        for _ in 0..=self.insts.len() {
            match v {
                V::Global(g) => {
                    let global = &self.globals[g as usize];
                    let root = if global.init.is_some() {
                        PtrRoot::ConstGlobal(g)
                    } else if escaped.get(g as usize).copied().unwrap_or(true) {
                        PtrRoot::Unknown
                    } else if global.space == 0 {
                        PtrRoot::PrivateGlobal(g)
                    } else if global.space == 3 {
                        PtrRoot::SharedGlobal(g)
                    } else {
                        PtrRoot::Unknown
                    };
                    let mut cur_ty = global.ty;
                    let g_space = global.space;
                    let mut path: Vec<u64> = Vec::new();
                    let mut parent_array_len: Option<u32> = None;
                    for (gep_ty, res_ty, idx) in hops.into_iter().rev() {
                        if gep_ty != cur_ty || idx.is_empty() {
                            return (root, PtrPath::Dynamic);
                        }
                        let mut consts = Vec::with_capacity(idx.len());
                        for ix in idx {
                            let Some((bits, k)) = self.int_k(ix) else {
                                return (root, PtrPath::Dynamic);
                            };
                            if bits == 0 {
                                return (root, PtrPath::Dynamic);
                            }
                            consts.push(signed(bits, k));
                        }
                        let s0 = consts[0];
                        if s0 != 0 {
                            let (Some(len), Some(last)) = (parent_array_len, path.last_mut())
                            else {
                                return (root, PtrPath::Dynamic);
                            };
                            let next = i128::from(*last) + i128::from(s0);
                            if next < 0 || next >= i128::from(len) {
                                return (root, PtrPath::Dynamic);
                            }
                            *last = next as u64;
                        }
                        for &s in &consts[1..] {
                            if s < 0 {
                                return (root, PtrPath::Dynamic);
                            }
                            match &self.types[cur_ty.0 as usize] {
                                TypeDef::Array(len, elem) if (s as u64) < u64::from(*len) => {
                                    path.push(s as u64);
                                    parent_array_len = Some(*len);
                                    cur_ty = *elem;
                                }
                                TypeDef::Struct(_, fields) if (s as u64) < fields.len() as u64 => {
                                    path.push(s as u64);
                                    parent_array_len = None;
                                    cur_ty = fields[s as usize];
                                }
                                _ => return (root, PtrPath::Dynamic),
                            }
                        }
                        if !matches!(
                            self.types[res_ty.0 as usize],
                            TypeDef::Ptr(pt, sp) if pt == cur_ty && sp == g_space
                        ) {
                            return (root, PtrPath::Dynamic);
                        }
                    }
                    if !self.is_scalar_ty(cur_ty) {
                        return (root, PtrPath::Dynamic);
                    }
                    return (root, PtrPath::Const(cur_ty, path));
                }
                V::Inst(id) => {
                    let inst = &self.insts[id as usize];
                    let Op::Gep(gep_ty, base, idx) = &inst.op else {
                        return (PtrRoot::Unknown, PtrPath::Dynamic);
                    };
                    hops.push((*gep_ty, inst.ty, idx.clone()));
                    v = *base;
                }
                _ => return (PtrRoot::Unknown, PtrPath::Dynamic),
            }
        }
        (PtrRoot::Unknown, PtrPath::Dynamic)
    }

    /// Per global: whether its address (or any GEP derived from it) escapes
    /// beyond direct `Gep`/`Load`/`Store`/`AtomicRmw`/`CmpXchg` pointer slots.
    fn escaped_globals(&self, order: &[usize]) -> Vec<bool> {
        let mut escaped = vec![false; self.globals.len()];
        if escaped.is_empty() {
            return escaped;
        }
        let mut gep_root: Vec<Option<u32>> = vec![None; self.insts.len()];
        let root_of = |gep_root: &[Option<u32>], v: V| match v {
            V::Global(g) => Some(g),
            V::Inst(i) => gep_root[i as usize],
            _ => None,
        };
        // Collect GEP roots in RPO order (bases dominate derived GEPs).
        for &b in order {
            for &i in &self.blocks[b].body {
                if let Op::Gep(_, base, _) = self.insts[i as usize].op {
                    gep_root[i as usize] = root_of(&gep_root, base);
                }
            }
        }
        let mark = |escaped: &mut [bool], gep_root: &[Option<u32>], v: V| {
            if let Some(g) = root_of(gep_root, v) {
                escaped[g as usize] = true;
            }
        };
        for &b in order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                match &self.insts[i as usize].op {
                    Op::Gep(_, _, idx) => {
                        for &ix in idx {
                            mark(&mut escaped, &gep_root, ix);
                        }
                    }
                    Op::Load(_) => {}
                    Op::Store(_, val) | Op::AtomicRmw(_, _, val) => {
                        mark(&mut escaped, &gep_root, *val);
                    }
                    Op::CmpXchg(_, exp, new) => {
                        mark(&mut escaped, &gep_root, *exp);
                        mark(&mut escaped, &gep_root, *new);
                    }
                    other => {
                        for_each_operand(other, |v| mark(&mut escaped, &gep_root, v));
                    }
                }
            }
        }
        escaped
    }

    /// Whether buffer / texture resource classes have no writes in this module.
    fn readonly_resource_classes(&self, ctx: OptCtx) -> (bool, bool) {
        let mut buf_ro = !ctx.writes_guest_memory;
        let mut tex_ro = true;
        let reached = self.reached();
        let annotation_kind = |h: V| -> Option<i64> {
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            let c = *fields.first()?;
            match self.consts.get(c as usize).map(|c| &c.1) {
                Some(Const::Int(v)) => Some(*v & 0xFF),
                _ => None,
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                let Op::Call(f, args) = &self.insts[i as usize].op else {
                    continue;
                };
                let name = self.funcs[*f as usize]
                    .name
                    .strip_prefix("dx.op.")
                    .unwrap_or(&self.funcs[*f as usize].name);
                if name.starts_with("rawBufferStore") || name.starts_with("bufferStore") {
                    buf_ro = false;
                } else if name.starts_with("textureStore") {
                    tex_ro = false;
                } else if name.starts_with("atomic") {
                    match args.get(1).copied().and_then(annotation_kind) {
                        Some(10..=12) => buf_ro = false,
                        Some(1..=9) => tex_ro = false,
                        _ => {
                            buf_ro = false;
                            tex_ro = false;
                        }
                    }
                }
                if !buf_ro && !tex_ro {
                    return (false, false);
                }
            }
        }
        (buf_ro, tex_ro)
    }

    /// What kind of instruction `i` is for merging.
    fn class(
        &self,
        effects: &[Effect],
        host_handles: &[V],
        ro_classes: (bool, bool),
        i: u32,
        deep_gep: bool,
    ) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                if deep_gep {
                    let mut cur = *p;
                    for _ in 0..=self.insts.len() {
                        match cur {
                            V::Global(g) if self.globals[g as usize].init.is_some() => {
                                return Effect::Pure;
                            }
                            V::Inst(g) => match &self.insts[g as usize].op {
                                Op::Gep(_, base, _) => cur = *base,
                                _ => break,
                            },
                            _ => break,
                        }
                    }
                    Effect::Reads
                } else {
                    let base = match *p {
                        V::Inst(g) => match &self.insts[g as usize].op {
                            Op::Gep(_, base, _) => *base,
                            _ => *p,
                        },
                        _ => *p,
                    };
                    match base {
                        V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                        _ => Effect::Reads,
                    }
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, args) => {
                let name = &self.funcs[*f as usize].name;
                if !host_handles.is_empty()
                    && name.starts_with("dx.op.rawBufferLoad.")
                    && args.get(1).is_some_and(|h| host_handles.contains(h))
                {
                    Effect::Pure
                } else if ro_classes.0
                    && (name.starts_with("dx.op.rawBufferLoad.")
                        || name.starts_with("dx.op.bufferLoad."))
                {
                    Effect::Pure
                } else if ro_classes.1
                    && (name.starts_with("dx.op.textureLoad.")
                        || name.starts_with("dx.op.sampleLevel.")
                        || name.starts_with("dx.op.sampleCmpLevelZero.")
                        || name.starts_with("dx.op.textureGather"))
                {
                    Effect::Pure
                } else {
                    effects[*f as usize]
                }
            }
        }
    }

    /// Collects annotated handles for immutable host root-SRV metadata tables
    /// (`SLOT_VIEW_ADDRESSES`, `SLOT_MEMORY`, `SLOT_STRIDES` in `ROOT_CBV_SPACE`).
    fn host_table_handles(&self) -> Vec<V> {
        use crate::emit::shader::{
            ROOT_CBV_SPACE, SLOT_MEMORY, SLOT_STRIDES, SLOT_TABLE_STRIDES, SLOT_VIEW_ADDRESSES,
        };
        let mut out = Vec::new();
        let Some(entry) = self.blocks.first() else {
            return out;
        };
        for &i in &entry.body {
            let Op::Call(f, args) = &self.insts[i as usize].op else {
                continue;
            };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
                continue;
            }
            let Some(&V::Inst(src)) = args.get(1) else {
                continue;
            };
            let Op::Call(cf, cargs) = &self.insts[src as usize].op else {
                continue;
            };
            if self.funcs[*cf as usize].name != "dx.op.createHandleFromBinding" {
                continue;
            }
            let Some(&V::Const(bind)) = cargs.get(1) else {
                continue;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                continue;
            };
            if fields.len() < 4 {
                continue;
            }
            let int_at = |k: usize| match self.consts.get(fields[k] as usize).map(|c| &c.1) {
                Some(Const::Int(v)) => Some(*v),
                _ => None,
            };
            let (Some(lo), Some(hi), Some(space), Some(kind)) =
                (int_at(0), int_at(1), int_at(2), int_at(3))
            else {
                continue;
            };
            if lo == hi
                && space == i64::from(ROOT_CBV_SPACE)
                && kind == 0
                && matches!(
                    lo,
                    s if s == i64::from(SLOT_VIEW_ADDRESSES)
                        || s == i64::from(SLOT_MEMORY)
                        || s == i64::from(SLOT_STRIDES)
                        || s == i64::from(SLOT_TABLE_STRIDES)
                )
            {
                out.push(V::Inst(i));
            }
        }
        out
    }

    fn key(&self, i: u32, ext_fold: bool) -> Option<Key> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                // Integer sums, products and bit operations whichever way
                // round; float ones as written (which NaN an operation of
                // two NaNs gives is the hardware's choice by operand).
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => {
                if ext_fold {
                    let (cp, ca, cb) = canonical_cmp(*p, *a, *b);
                    Key::Cmp(cp, ca, cb)
                } else {
                    Key::Cmp(*p, *a, *b)
                }
            }
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            Op::Call(f, args) => Key::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => Key::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => Key::Load(*p),
            _ => return None,
        })
    }

    /// [`FOLD`], [`EXTRA_EXT_FOLD`], [`REUSE`], [`FACTS`], [`LOADS`],
    /// [`EXTRA_MEM_FWD`] and [`EXTRA_BARRIERS`]: one walk over the dominator
    /// tree. Returns whether anything changed.
    fn merge_with_flags(
        &mut self,
        passes: u32,
        extra: u32,
        flags: OptFlags,
        ctx: OptCtx,
    ) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let ext_fold = extra & EXTRA_EXT_FOLD != 0;
        let mem_fwd = extra & EXTRA_MEM_FWD != 0;
        let barriers_on = extra & EXTRA_BARRIERS != 0;
        let use_kb = flags.narrow64_bits || flags.exact_lower;
        let mut effects = self.effects();
        let host_handles = if flags.host_tables {
            self.host_table_handles()
        } else {
            Vec::new()
        };
        let ro_classes = if flags.readonly_loads {
            self.readonly_resource_classes(ctx)
        } else {
            (false, false)
        };
        let tree = self.dominator_tree();
        let escaped = if mem_fwd || barriers_on {
            self.escaped_globals(&tree.order)
        } else {
            Vec::new()
        };
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut kb: Vec<(u64, u64)> = if use_kb {
            vec![(0, 0); self.insts.len()]
        } else {
            Vec::new()
        };
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 || ext_fold {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known: HashMap<Key, V> = HashMap::new();
        // Base `LOADS` path (when `EXTRA_MEM_FWD` is off): block reads since last store.
        let mut read: HashMap<Key, V> = HashMap::new();
        // `EXTRA_MEM_FWD` alias-aware per-block memory tracking.
        let mut read_mem: HashMap<Key, V> = HashMap::new();
        let mut read_lanes: HashMap<Key, V> = HashMap::new();
        let mut shared_const: HashMap<(u32, Vec<u64>), V> = HashMap::new();
        let mut shared_dyn: HashMap<(u32, V, Ty), V> = HashMap::new();
        let mut unknown_loads: HashMap<V, V> = HashMap::new();
        let mut pending_const_stores: HashMap<(u32, Vec<u64>), usize> = HashMap::new();
        let mut pending_dyn_stores: HashMap<(u32, V, Ty), usize> = HashMap::new();
        let mut exit_private: Vec<Option<PrivateVals>> = if mem_fwd {
            vec![None; self.blocks.len()]
        } else {
            Vec::new()
        };
        let mut facts = Facts::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(usize, Vec<Key>, Learned),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(b, keys, learned) => {
                    for k in keys {
                        known.remove(&k);
                    }
                    for v in learned.bits {
                        facts.bits.remove(&v);
                    }
                    for k in learned.compares {
                        facts.compares.remove(&k);
                    }
                    if mem_fwd {
                        exit_private[b] = None;
                    }
                    continue;
                }
            };
            let mut added = Vec::new();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            let mut learned = Learned::default();
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(
                    &repl,
                    resolve(&repl, c),
                    b == t,
                    &mut facts,
                    &mut learned,
                    8,
                    ext_fold,
                );
            }
            let known_bit = |facts: &Facts, v: V| match facts.bits.get(&v) {
                Some(true) => yes,
                Some(false) => no,
                None => v,
            };
            read.clear();
            let mut priv_vals = if mem_fwd {
                read_mem.clear();
                read_lanes.clear();
                shared_const.clear();
                shared_dyn.clear();
                unknown_loads.clear();
                pending_const_stores.clear();
                pending_dyn_stores.clear();
                if let [p] = tree.preds[b][..] {
                    exit_private[p].clone().unwrap_or_default()
                } else {
                    PrivateVals::default()
                }
            } else {
                PrivateVals::default()
            };
            let mut barriers = BarrierState::default();
            let mut dropped_kept = false;
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                let mut joins: HashMap<Vec<(usize, V)>, V> = HashMap::new();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = incoming
                        .iter()
                        .map(|&(v, from)| (from, resolve(&repl, v)))
                        .collect();
                    key.sort();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    let bit = known_bit(&facts, v);
                    changed |= bit != v;
                    bit
                });
                if let Op::Cmp(p, x, y) = self.insts[i as usize].op {
                    let lookup = if ext_fold {
                        canonical_cmp(p, x, y)
                    } else {
                        (p, x, y)
                    };
                    if let Some(&holds) = facts.compares.get(&lookup) {
                        repl[i as usize] = Some(if holds { yes } else { no });
                        changed = true;
                        continue;
                    }
                }
                if (passes & FOLD != 0 || ext_fold)
                    && let Some(v) = self
                        .simplify(i, ext_fold, &mut changed)
                        .or_else(|| {
                            flags
                                .narrow64_bits
                                .then(|| self.simplify_narrow64_bits(i, &kb, &mut changed))
                                .flatten()
                        })
                        .or_else(|| {
                            flags
                                .exact_lower
                                .then(|| {
                                    self.simplify_exact_lower(
                                        i,
                                        &kb,
                                        ctx.wave_size,
                                        &mut effects,
                                        &mut changed,
                                    )
                                })
                                .flatten()
                        })
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                if ext_fold
                    && passes & FACTS != 0
                    && let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&canonical_cmp(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if use_kb {
                    kb[i as usize] = self.compute_known_bits(i, &kb);
                }
                let class = self.class(&effects, &host_handles, ro_classes, i, mem_fwd);
                if passes & REUSE != 0
                    && class == Effect::Pure
                    && let Some(key) = self.key(i, ext_fold)
                {
                    if let Some(&first) = known.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    known.insert(key.clone(), V::Inst(i));
                    added.push(key);
                }
                if !mem_fwd {
                    // Base `LOADS` path (byte-identical when `EXTRA_MEM_FWD` is off).
                    if passes & LOADS != 0
                        && matches!(class, Effect::Reads | Effect::Lanes)
                        && let Some(key) = self.key(i, ext_fold)
                    {
                        if let Some(&first) = read.get(&key) {
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                        read.insert(key, V::Inst(i));
                    }
                    if class == Effect::Writes {
                        read.clear();
                    }
                    if barriers_on {
                        match self.insts[i as usize].op.clone() {
                            Op::Load(_) if class == Effect::Pure => {
                                barriers.on_load(PtrRoot::ConstGlobal(0));
                            }
                            Op::Load(ptr) => {
                                let (root, _) = self.trace_ptr(ptr, &escaped);
                                barriers.on_load(root);
                            }
                            Op::Store(..)
                            | Op::AtomicRmw(..)
                            | Op::CmpXchg(..)
                            | Op::Phi(_) => barriers.reset(),
                            Op::Call(f, args) => match class {
                                Effect::Reads | Effect::Lanes => barriers.reset(),
                                Effect::Pure => {
                                    if self.funcs[f as usize].attr != Some(Attr::ReadNone) {
                                        barriers.reset();
                                    }
                                }
                                Effect::Writes => match write_kind(&self.funcs[f as usize]) {
                                    WriteKind::Barrier => {
                                        let mode = if args.len() == 2
                                            && self.int_k(args[0]).is_some_and(|(_, op)| op == 80)
                                        {
                                            self.int_k(args[1]).map(|(_, m)| m)
                                        } else {
                                            None
                                        };
                                        if self.is_void(self.insts[i as usize].ty) {
                                            if barriers.on_barrier(
                                                mode,
                                                &mut kept,
                                                &mut dropped_kept,
                                                &mut changed,
                                            ) {
                                                continue;
                                            }
                                        } else {
                                            barriers.reset();
                                        }
                                    }
                                    WriteKind::OutputOnly => barriers.on_non_lds_sink_store(),
                                    WriteKind::ResourceMemory => {
                                        let name = self.funcs[f as usize]
                                            .name
                                            .strip_prefix("dx.op.")
                                            .unwrap_or(&self.funcs[f as usize].name);
                                        if name.starts_with("atomic") {
                                            barriers.reset();
                                        } else {
                                            barriers.on_non_lds_sink_store();
                                        }
                                    }
                                    WriteKind::All => barriers.reset(),
                                },
                            },
                            _ => {}
                        }
                    }
                } else {
                    match self.insts[i as usize].op.clone() {
                        Op::Load(_) if class == Effect::Pure => {
                            barriers.on_load(PtrRoot::ConstGlobal(0));
                        }
                        Op::Load(ptr) => {
                            let val_ty = self.insts[i as usize].ty;
                            let (root, raw_path) = self.trace_ptr(ptr, &escaped);
                            let path = match raw_path {
                                PtrPath::Const(leaf_ty, cp) if leaf_ty == val_ty => {
                                    PtrPath::Const(leaf_ty, cp)
                                }
                                _ => PtrPath::Dynamic,
                            };
                            match root {
                                PtrRoot::PrivateGlobal(g) => {
                                    let hit = match &path {
                                        PtrPath::Const(_, cp) => {
                                            priv_vals.const_vals.get(&(g, cp.clone())).copied()
                                        }
                                        PtrPath::Dynamic => {
                                            priv_vals.dyn_vals.get(&(g, ptr, val_ty)).copied()
                                        }
                                    };
                                    if let Some(v) = hit {
                                        repl[i as usize] = Some(v);
                                        changed = true;
                                        continue;
                                    }
                                    match path {
                                        PtrPath::Const(_, cp) => {
                                            pending_const_stores
                                                .retain(|(pg, pp), _| !(*pg == g && *pp == cp));
                                            pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                            priv_vals.const_vals.insert((g, cp), V::Inst(i));
                                        }
                                        PtrPath::Dynamic => {
                                            pending_const_stores.retain(|(pg, _), _| *pg != g);
                                            pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                            priv_vals
                                                .dyn_vals
                                                .insert((g, ptr, val_ty), V::Inst(i));
                                        }
                                    }
                                }
                                PtrRoot::SharedGlobal(g) => {
                                    let hit = match &path {
                                        PtrPath::Const(_, cp) => {
                                            shared_const.get(&(g, cp.clone())).copied()
                                        }
                                        PtrPath::Dynamic => {
                                            shared_dyn.get(&(g, ptr, val_ty)).copied()
                                        }
                                    };
                                    if let Some(v) = hit {
                                        repl[i as usize] = Some(v);
                                        changed = true;
                                        continue;
                                    }
                                    match path {
                                        PtrPath::Const(_, cp) => {
                                            pending_const_stores
                                                .retain(|(pg, pp), _| !(*pg == g && *pp == cp));
                                            pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                            shared_const.insert((g, cp), V::Inst(i));
                                        }
                                        PtrPath::Dynamic => {
                                            pending_const_stores.retain(|(pg, _), _| *pg != g);
                                            pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                            shared_dyn.insert((g, ptr, val_ty), V::Inst(i));
                                        }
                                    }
                                }
                                PtrRoot::Unknown => {
                                    if let Some(&first) = unknown_loads.get(&ptr)
                                        && self.type_of(first) == val_ty
                                    {
                                        repl[i as usize] = Some(first);
                                        changed = true;
                                        continue;
                                    }
                                    unknown_loads.insert(ptr, V::Inst(i));
                                }
                                PtrRoot::ConstGlobal(_) => {}
                            }
                            barriers.on_load(root);
                        }
                        Op::Store(ptr, val) => {
                            let val_ty = self.type_of(val);
                            let (root, raw_path) = self.trace_ptr(ptr, &escaped);
                            let path = match raw_path {
                                PtrPath::Const(leaf_ty, cp) if leaf_ty == val_ty => {
                                    PtrPath::Const(leaf_ty, cp)
                                }
                                _ => PtrPath::Dynamic,
                            };
                            match root {
                                PtrRoot::PrivateGlobal(g) => match path {
                                    PtrPath::Const(_, cp) => {
                                        let slot = (g, cp);
                                        if priv_vals.const_vals.get(&slot) == Some(&val) {
                                            changed = true;
                                            continue;
                                        }
                                        if let Some(prev) = pending_const_stores.remove(&slot) {
                                            kept[prev] = u32::MAX;
                                            dropped_kept = true;
                                            changed = true;
                                        }
                                        priv_vals.dyn_vals.retain(|(pg, _, _), _| *pg != g);
                                        pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                        priv_vals.const_vals.insert(slot.clone(), val);
                                        let pos = kept.len();
                                        kept.push(i);
                                        pending_const_stores.insert(slot, pos);
                                        barriers.reset();
                                        continue;
                                    }
                                    PtrPath::Dynamic => {
                                        let slot = (g, ptr, val_ty);
                                        if priv_vals.dyn_vals.get(&slot) == Some(&val) {
                                            changed = true;
                                            continue;
                                        }
                                        if let Some(prev) = pending_dyn_stores.remove(&slot) {
                                            kept[prev] = u32::MAX;
                                            dropped_kept = true;
                                            changed = true;
                                        }
                                        pending_const_stores.retain(|(pg, _), _| *pg != g);
                                        pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                        priv_vals.const_vals.retain(|(pg, _), _| *pg != g);
                                        priv_vals.dyn_vals.retain(|(pg, _, _), _| *pg != g);
                                        priv_vals.dyn_vals.insert(slot, val);
                                        let pos = kept.len();
                                        kept.push(i);
                                        pending_dyn_stores.insert(slot, pos);
                                        barriers.reset();
                                        continue;
                                    }
                                },
                                PtrRoot::SharedGlobal(g) => match path {
                                    PtrPath::Const(_, cp) => {
                                        let slot = (g, cp);
                                        if let Some(prev) = pending_const_stores.remove(&slot) {
                                            kept[prev] = u32::MAX;
                                            dropped_kept = true;
                                            changed = true;
                                        }
                                        // Never forward space-3 stores to later loads:
                                        // single-wave programs (native wave64) rely on
                                        // wave-ordered LDS exchange without barriers.
                                        shared_const.remove(&slot);
                                        shared_dyn.retain(|(pg, _, _), _| *pg != g);
                                        pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                        let pos = kept.len();
                                        kept.push(i);
                                        pending_const_stores.insert(slot, pos);
                                        barriers.reset();
                                        continue;
                                    }
                                    PtrPath::Dynamic => {
                                        let slot = (g, ptr, val_ty);
                                        if let Some(prev) = pending_dyn_stores.remove(&slot) {
                                            kept[prev] = u32::MAX;
                                            dropped_kept = true;
                                            changed = true;
                                        }
                                        pending_const_stores.retain(|(pg, _), _| *pg != g);
                                        pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                        shared_const.retain(|(pg, _), _| *pg != g);
                                        shared_dyn.retain(|(pg, _, _), _| *pg != g);
                                        let pos = kept.len();
                                        kept.push(i);
                                        pending_dyn_stores.insert(slot, pos);
                                        barriers.reset();
                                        continue;
                                    }
                                },
                                PtrRoot::Unknown | PtrRoot::ConstGlobal(_) => {
                                    unknown_loads.clear();
                                }
                            }
                            barriers.reset();
                        }
                        Op::AtomicRmw(_, ptr, _) | Op::CmpXchg(ptr, _, _) => {
                            let (root, _) = self.trace_ptr(ptr, &escaped);
                            match root {
                                PtrRoot::PrivateGlobal(g) => {
                                    priv_vals.const_vals.retain(|(pg, _), _| *pg != g);
                                    priv_vals.dyn_vals.retain(|(pg, _, _), _| *pg != g);
                                    pending_const_stores.retain(|(pg, _), _| *pg != g);
                                    pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                }
                                PtrRoot::SharedGlobal(g) => {
                                    shared_const.retain(|(pg, _), _| *pg != g);
                                    shared_dyn.retain(|(pg, _, _), _| *pg != g);
                                    pending_const_stores.retain(|(pg, _), _| *pg != g);
                                    pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                }
                                PtrRoot::Unknown | PtrRoot::ConstGlobal(_) => {
                                    unknown_loads.clear();
                                }
                            }
                            barriers.reset();
                        }
                        Op::Call(f, args) => match class {
                            Effect::Reads => {
                                if let Some(key) = self.key(i, ext_fold) {
                                    if let Some(&first) = read_mem.get(&key) {
                                        repl[i as usize] = Some(first);
                                        changed = true;
                                        continue;
                                    }
                                    read_mem.insert(key, V::Inst(i));
                                }
                                barriers.reset();
                            }
                            Effect::Lanes => {
                                if let Some(key) = self.key(i, ext_fold) {
                                    if let Some(&first) = read_lanes.get(&key) {
                                        repl[i as usize] = Some(first);
                                        changed = true;
                                        continue;
                                    }
                                    read_lanes.insert(key, V::Inst(i));
                                }
                                barriers.reset();
                            }
                            Effect::Writes => match write_kind(&self.funcs[f as usize]) {
                                WriteKind::Barrier => {
                                    let mode = if args.len() == 2
                                        && self.int_k(args[0]).is_some_and(|(_, op)| op == 80)
                                    {
                                        self.int_k(args[1]).map(|(_, m)| m)
                                    } else {
                                        None
                                    };
                                    if barriers_on && self.is_void(self.insts[i as usize].ty) {
                                        if barriers.on_barrier(
                                            mode,
                                            &mut kept,
                                            &mut dropped_kept,
                                            &mut changed,
                                        ) {
                                            continue;
                                        }
                                    } else {
                                        barriers.reset();
                                    }
                                    let touches_lds = mode.is_none_or(|m| m & (1 | 8) != 0);
                                    let touches_uav = mode.is_none_or(|m| m & (1 | 2 | 4) != 0);
                                    if touches_lds {
                                        shared_const.clear();
                                        shared_dyn.clear();
                                        unknown_loads.clear();
                                        pending_const_stores.retain(|(pg, _), _| {
                                            self.globals[*pg as usize].space == 0
                                        });
                                        pending_dyn_stores.retain(|(pg, _, _), _| {
                                            self.globals[*pg as usize].space == 0
                                        });
                                    }
                                    if touches_uav {
                                        read_mem.clear();
                                    }
                                }
                                WriteKind::OutputOnly => barriers.on_non_lds_sink_store(),
                                WriteKind::ResourceMemory => {
                                    read_mem.clear();
                                    let name = self.funcs[f as usize]
                                        .name
                                        .strip_prefix("dx.op.")
                                        .unwrap_or(&self.funcs[f as usize].name);
                                    if name.starts_with("atomic") {
                                        barriers.reset();
                                    } else {
                                        barriers.on_non_lds_sink_store();
                                    }
                                }
                                WriteKind::All => {
                                    let is_discard = self.funcs[f as usize]
                                        .name
                                        .strip_prefix("dx.op.")
                                        .unwrap_or(&self.funcs[f as usize].name)
                                        == "discard";
                                    read_mem.clear();
                                    read_lanes.clear();
                                    shared_const.clear();
                                    shared_dyn.clear();
                                    unknown_loads.clear();
                                    pending_const_stores.clear();
                                    pending_dyn_stores.clear();
                                    if !is_discard {
                                        priv_vals = PrivateVals::default();
                                    }
                                    barriers.reset();
                                }
                            },
                            Effect::Pure => {
                                if self.funcs[f as usize].attr != Some(Attr::ReadNone) {
                                    barriers.reset();
                                }
                            }
                        },
                        Op::Phi(_) => barriers.reset(),
                        _ => {}
                    }
                }
                kept.push(i);
            }
            if barriers_on && matches!(self.blocks[b].term, Some(Term::Ret)) {
                barriers.on_ret(&mut kept, &mut dropped_kept, &mut changed);
            }
            if dropped_kept {
                kept.retain(|&id| id != u32::MAX);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = known_bit(&facts, resolve(&repl, c));
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            if mem_fwd
                && (!priv_vals.const_vals.is_empty() || !priv_vals.dyn_vals.is_empty())
                && tree.children[b].iter().any(|&c| tree.preds[c].len() == 1)
            {
                exit_private[b] = Some(priv_vals);
            }
            steps.push(Step::Leave(b, added, learned));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    fn known_bits_of(&self, kb: &[(u64, u64)], v: V) -> (u64, u64) {
        match v {
            V::Inst(i) => kb.get(i as usize).copied().unwrap_or((0, 0)),
            V::Const(_) => match self.int_k(v) {
                Some((bits, x)) => {
                    let all = mask(bits);
                    (all & !x, x & all)
                }
                None => (0, 0),
            },
            _ => (0, 0),
        }
    }

    fn compute_known_bits(&self, i: u32, kb: &[(u64, u64)]) -> (u64, u64) {
        let Some(bits) = self.int_bits(self.insts[i as usize].ty) else {
            return (0, 0);
        };
        let all = mask(bits);
        match &self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                let (za, oa) = self.known_bits_of(kb, *a);
                let (zb, ob) = self.known_bits_of(kb, *b);
                let amt = self
                    .int_k(*b)
                    .and_then(|(_, y)| u32::try_from(y).ok().filter(|&y| y < bits));
                match op {
                    Bin::And => ((za | zb) & all, (oa & ob) & all),
                    Bin::Or => ((za & zb) & all, (oa | ob) & all),
                    Bin::Xor => (((za & zb) | (oa & ob)) & all, ((za & ob) | (oa & zb)) & all),
                    Bin::Shl => match amt {
                        Some(k) => {
                            let low = mask(k);
                            ((((za << k) | low) & all), (oa << k) & all)
                        }
                        None => (0, 0),
                    },
                    Bin::LShr => match amt {
                        Some(k) => {
                            let hi = all & !mask(bits - k);
                            (((za >> k) | hi) & all, (oa >> k) & all)
                        }
                        None => (0, 0),
                    },
                    _ => (0, 0),
                }
            }
            Op::Cast(op, x) => {
                let from = self.int_bits(self.type_of(*x));
                let (zx, ox) = self.known_bits_of(kb, *x);
                match (op, from) {
                    (Cast::ZExt, Some(f)) => {
                        let lo = mask(f);
                        ((zx & lo) | (all & !lo), ox & lo)
                    }
                    (Cast::Trunc, _) => (zx & all, ox & all),
                    _ => (0, 0),
                }
            }
            Op::Select(_, t, f) => {
                let (zt, ot) = self.known_bits_of(kb, *t);
                let (zf, of) = self.known_bits_of(kb, *f);
                ((zt & zf) & all, (ot & of) & all)
            }
            Op::Call(f, args)
                if self.funcs[*f as usize].name == "dx.op.binary.i32"
                    && args.len() == 3
                    && self.int_k(args[0]).is_some_and(|(_, op)| op == 40) =>
            {
                let (za, _) = self.known_bits_of(kb, args[1]);
                let (zb, _) = self.known_bits_of(kb, args[2]);
                let u = (all & !za).min(all & !zb);
                let fit = if u == 0 {
                    0
                } else {
                    u64::MAX >> u.leading_zeros()
                };
                ((all & !fit) & all, 0)
            }
            _ => (0, 0),
        }
    }

    fn extract_i32_word(&mut self, v: V, high: bool) -> Option<V> {
        let i32t = self.int(32);
        if let Some((64, k)) = self.int_k(v) {
            let w = if high { k >> 32 } else { k };
            return Some(self.k(i32t, 32, w));
        }
        let V::Inst(idx) = v else {
            return None;
        };
        match self.insts[idx as usize].op {
            Op::Cast(Cast::ZExt, x) if self.int_bits(self.type_of(x)) == Some(32) => {
                Some(if high { self.k(i32t, 32, 0) } else { x })
            }
            Op::Bin(Bin::Shl, V::Inst(z), s)
                if self.int_k(s).is_some_and(|(_, k)| k == 32)
                    && matches!(self.insts[z as usize].op, Op::Cast(Cast::ZExt, x) if self.int_bits(self.type_of(x)) == Some(32)) =>
            {
                let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op else {
                    unreachable!()
                };
                Some(if high { x } else { self.k(i32t, 32, 0) })
            }
            Op::Bin(Bin::Or, a, b) => {
                let (lo_a, hi_a) = (
                    self.extract_i32_word(a, false),
                    self.extract_i32_word(a, true),
                );
                let (lo_b, hi_b) = (
                    self.extract_i32_word(b, false),
                    self.extract_i32_word(b, true),
                );
                let is_zero = |v: Option<V>| v.and_then(|x| self.int_k(x)).is_some_and(|(_, k)| k == 0);
                if is_zero(hi_a) && is_zero(lo_b) {
                    if high { hi_b } else { lo_a }
                } else if is_zero(lo_a) && is_zero(hi_b) {
                    if high { hi_a } else { lo_b }
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn simplify_narrow64_bits(
        &mut self,
        i: u32,
        kb: &[(u64, u64)],
        changed: &mut bool,
    ) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        let op = self.insts[i as usize].op.clone();
        match op {
            Op::Bin(Bin::And, a, b) => {
                let bits = self.int_bits(ty)?;
                let all = mask(bits);
                let (za, oa) = self.known_bits_of(kb, a);
                let (zb, ob) = self.known_bits_of(kb, b);
                if ((!za & !zb) & all) == 0 {
                    return Some(self.k(ty, bits, 0));
                }
                if ((!za & !ob) & all) == 0 {
                    return Some(a);
                }
                if ((!zb & !oa) & all) == 0 {
                    return Some(b);
                }
                if let (V::Inst(ax), Some((_, c2))) = (a, self.int_k(b))
                    && let Op::Bin(Bin::And, u, m1) = self.insts[ax as usize].op
                    && let Some((_, c1)) = self.int_k(m1)
                {
                    let combined = self.k(ty, bits, c1 & c2);
                    self.insts[i as usize].op = Op::Bin(Bin::And, u, combined);
                    *changed = true;
                }
                None
            }
            Op::Bin(Bin::Or, a, b) => {
                let bits = self.int_bits(ty)?;
                let all = mask(bits);
                let (za, oa) = self.known_bits_of(kb, a);
                let (zb, ob) = self.known_bits_of(kb, b);
                if ((!zb & !oa) & all) == 0 {
                    return Some(a);
                }
                if ((!za & !ob) & all) == 0 {
                    return Some(b);
                }
                None
            }
            Op::Cmp(p, a, b) if (pred::EQ..=pred::IULE).contains(&p) => {
                let bits = self.int_bits(self.type_of(a))?;
                let all = mask(bits);
                let (za, oa) = self.known_bits_of(kb, a);
                let (zb, ob) = self.known_bits_of(kb, b);
                let (min_a, max_a) = (oa & all, all & !za);
                let (min_b, max_b) = (ob & all, all & !zb);
                let diff_bits = ((oa & zb) | (za & ob)) & all != 0;
                let res = match p {
                    pred::EQ if diff_bits => Some(false),
                    pred::NE if diff_bits => Some(true),
                    pred::IULT if max_a < min_b => Some(true),
                    pred::IULT if min_a >= max_b => Some(false),
                    pred::IULE if max_a <= min_b => Some(true),
                    pred::IULE if min_a > max_b => Some(false),
                    pred::IUGT if min_a > max_b => Some(true),
                    pred::IUGT if max_a <= min_b => Some(false),
                    pred::IUGE if min_a >= max_b => Some(true),
                    pred::IUGE if max_a < min_b => Some(false),
                    _ => None,
                }?;
                Some(self.bool(res))
            }
            Op::Call(f, args)
                if self.funcs[f as usize].name == "dx.op.binary.i32"
                    && args.len() == 3
                    && self.int_k(args[0]).is_some_and(|(_, code)| code == 40) =>
            {
                let (a, b) = (args[1], args[2]);
                let all = mask(32);
                let (za, _) = self.known_bits_of(kb, a);
                let (zb, _) = self.known_bits_of(kb, b);
                let (max_a, max_b) = (all & !za, all & !zb);
                if let Some((_, k)) = self.int_k(b)
                    && max_a <= k
                {
                    return Some(a);
                }
                if let Some((_, k)) = self.int_k(a)
                    && max_b <= k
                {
                    return Some(b);
                }
                if let (V::Inst(inner), Some((_, k2))) = (a, self.int_k(b))
                    && let Op::Call(fi, iargs) = &self.insts[inner as usize].op
                    && self.funcs[*fi as usize].name == "dx.op.binary.i32"
                    && iargs.len() == 3
                    && self.int_k(iargs[0]).is_some_and(|(_, code)| code == 40)
                    && let Some((_, k1)) = self.int_k(iargs[2])
                {
                    let (op_k, u) = (iargs[0], iargs[1]);
                    let k = self.i32(k1.min(k2) as u32);
                    self.insts[i as usize].op = Op::Call(f, vec![op_k, u, k]);
                    *changed = true;
                }
                None
            }
            Op::Cast(Cast::Trunc, x)
                if self.int_bits(ty) == Some(32) && self.int_bits(self.type_of(x)) == Some(64) =>
            {
                if let Some(w) = self.extract_i32_word(x, false) {
                    return Some(w);
                }
                let V::Inst(src) = x else {
                    return None;
                };
                match self.insts[src as usize].op.clone() {
                    Op::Bin(
                        bin @ (Bin::Add | Bin::Sub | Bin::Mul | Bin::And | Bin::Or | Bin::Xor),
                        a,
                        b,
                    ) => {
                        if let (Some(wa), Some(wb)) = (
                            self.extract_i32_word(a, false),
                            self.extract_i32_word(b, false),
                        ) {
                            self.insts[i as usize].op = Op::Bin(bin, wa, wb);
                            *changed = true;
                        }
                        None
                    }
                    Op::Bin(Bin::Shl, a, amt) => {
                        let (_, k) = self.int_k(amt)?;
                        if (32..64).contains(&k) {
                            return Some(self.i32(0));
                        }
                        if k < 32
                            && let Some(lo) = self.extract_i32_word(a, false)
                        {
                            let s = self.i32(k as u32);
                            self.insts[i as usize].op = Op::Bin(Bin::Shl, lo, s);
                            *changed = true;
                        }
                        None
                    }
                    Op::Bin(op @ (Bin::LShr | Bin::AShr), a, amt) => {
                        let (_, k) = self.int_k(amt)?;
                        if k == 0 {
                            return self.extract_i32_word(a, false);
                        }
                        if k == 32 {
                            return self.extract_i32_word(a, true);
                        }
                        if (33..64).contains(&k)
                            && let Some(hi) = self.extract_i32_word(a, true)
                        {
                            let s = self.i32((k - 32) as u32);
                            self.insts[i as usize].op = Op::Bin(op, hi, s);
                            *changed = true;
                        }
                        None
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Narrows single-use 64-bit arithmetic/shift/select trees feeding 32-bit
    /// `Trunc`s down to 32-bit instructions.
    fn narrow64_truncs(&mut self) -> bool {
        let reached = self.reached();
        let mut uses = vec![0u32; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(k) = v {
                        uses[k as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                uses[c as usize] += 1;
            }
        }
        let i32t = self.int(32);
        let mut changed = false;
        let tree = self.dominator_tree();
        for &b in &tree.order {
            if !reached[b] {
                continue;
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut next = Vec::with_capacity(body.len());
            for i in body {
                if let Op::Cast(Cast::Trunc, V::Inst(src)) = self.insts[i as usize].op
                    && self.int_bits(self.insts[i as usize].ty) == Some(32)
                    && self.int_bits(self.insts[src as usize].ty) == Some(64)
                    && uses[src as usize] == 1
                {
                    match self.insts[src as usize].op.clone() {
                        Op::Bin(
                            op @ (Bin::Add | Bin::Sub | Bin::Mul | Bin::And | Bin::Or | Bin::Xor),
                            a,
                            bop,
                        ) => {
                            let ta = match self.extract_i32_word(a, false) {
                                Some(w) => w,
                                None => {
                                    let idx = self.insts.len() as u32;
                                    self.insts.push(super::Inst {
                                        ty: i32t,
                                        op: Op::Cast(Cast::Trunc, a),
                                    });
                                    next.push(idx);
                                    V::Inst(idx)
                                }
                            };
                            let tb = match self.extract_i32_word(bop, false) {
                                Some(w) => w,
                                None => {
                                    let idx = self.insts.len() as u32;
                                    self.insts.push(super::Inst {
                                        ty: i32t,
                                        op: Op::Cast(Cast::Trunc, bop),
                                    });
                                    next.push(idx);
                                    V::Inst(idx)
                                }
                            };
                            self.insts[i as usize].op = Op::Bin(op, ta, tb);
                            changed = true;
                        }
                        Op::Bin(Bin::Shl, a, amt)
                            if self.int_k(amt).is_some_and(|(_, k)| k < 32) =>
                        {
                            let (_, k) = self.int_k(amt).unwrap();
                            let ta = match self.extract_i32_word(a, false) {
                                Some(w) => w,
                                None => {
                                    let idx = self.insts.len() as u32;
                                    self.insts.push(super::Inst {
                                        ty: i32t,
                                        op: Op::Cast(Cast::Trunc, a),
                                    });
                                    next.push(idx);
                                    V::Inst(idx)
                                }
                            };
                            let s = self.i32(k as u32);
                            self.insts[i as usize].op = Op::Bin(Bin::Shl, ta, s);
                            changed = true;
                        }
                        Op::Bin(Bin::LShr | Bin::AShr, a, amt)
                            if self.int_k(amt).is_some_and(|(_, k)| (1..32).contains(&k)) =>
                        {
                            let (_, k) = self.int_k(amt).unwrap();
                            if let (Some(lo), Some(hi)) = (
                                self.extract_i32_word(a, false),
                                self.extract_i32_word(a, true),
                            ) {
                                let ks = self.i32(k as u32);
                                let inv = self.i32((32 - k) as u32);
                                let lo_dn_idx = self.insts.len() as u32;
                                self.insts.push(super::Inst {
                                    ty: i32t,
                                    op: Op::Bin(Bin::LShr, lo, ks),
                                });
                                next.push(lo_dn_idx);
                                let hi_up_idx = self.insts.len() as u32;
                                self.insts.push(super::Inst {
                                    ty: i32t,
                                    op: Op::Bin(Bin::Shl, hi, inv),
                                });
                                next.push(hi_up_idx);
                                self.insts[i as usize].op =
                                    Op::Bin(Bin::Or, V::Inst(lo_dn_idx), V::Inst(hi_up_idx));
                                changed = true;
                            }
                        }
                        Op::Select(cond, t, f) => {
                            let tt = match self.extract_i32_word(t, false) {
                                Some(w) => w,
                                None => {
                                    let idx = self.insts.len() as u32;
                                    self.insts.push(super::Inst {
                                        ty: i32t,
                                        op: Op::Cast(Cast::Trunc, t),
                                    });
                                    next.push(idx);
                                    V::Inst(idx)
                                }
                            };
                            let tf = match self.extract_i32_word(f, false) {
                                Some(w) => w,
                                None => {
                                    let idx = self.insts.len() as u32;
                                    self.insts.push(super::Inst {
                                        ty: i32t,
                                        op: Op::Cast(Cast::Trunc, f),
                                    });
                                    next.push(idx);
                                    V::Inst(idx)
                                }
                            };
                            self.insts[i as usize].op = Op::Select(cond, tt, tf);
                            changed = true;
                        }
                        _ => {}
                    }
                }
                next.push(i);
            }
            self.blocks[b].body = next;
        }
        changed
    }

    /// Hoists loop-invariant pure values out of natural loops into an
    /// unconditional loop preheader.
    fn hoist_loops_with(&mut self, flags: OptFlags, ctx: OptCtx) -> bool {
        if self.blocks.len() < 2 {
            return false;
        }
        let effects = self.effects();
        let host_handles = if flags.host_tables {
            self.host_table_handles()
        } else {
            Vec::new()
        };
        let ro_classes = if flags.readonly_loads {
            self.readonly_resource_classes(ctx)
        } else {
            (false, false)
        };
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let mut idom = vec![usize::MAX; n];
        if !tree.order.is_empty() {
            idom[0] = 0;
        }
        for (p, kids) in tree.children.iter().enumerate() {
            for &c in kids {
                idom[c] = p;
            }
        }
        let dominates = |mut b: usize, a: usize| -> bool {
            while b != a && b != 0 && b < n && idom[b] != usize::MAX {
                b = idom[b];
            }
            b == a
        };
        // Collect natural loops keyed by header, ordered inner-most first.
        let mut loops: Vec<(usize, Vec<bool>)> = Vec::new();
        for h in 1..n {
            if idom[h] == usize::MAX {
                continue;
            }
            let backedges: Vec<usize> = tree.preds[h]
                .iter()
                .copied()
                .filter(|&p| idom[p] != usize::MAX && dominates(p, h))
                .collect();
            if backedges.is_empty() {
                continue;
            }
            let mut in_loop = vec![false; n];
            in_loop[h] = true;
            let mut stack = Vec::new();
            for tail in backedges {
                if !in_loop[tail] {
                    in_loop[tail] = true;
                    stack.push(tail);
                }
            }
            let mut reducible = true;
            while let Some(cur) = stack.pop() {
                for &p in &tree.preds[cur] {
                    if idom[p] == usize::MAX || !dominates(p, h) {
                        reducible = false;
                        break;
                    }
                    if !in_loop[p] {
                        in_loop[p] = true;
                        stack.push(p);
                    }
                }
                if !reducible {
                    break;
                }
            }
            if reducible {
                loops.push((h, in_loop));
            }
        }
        if loops.is_empty() {
            return false;
        }
        loops.sort_by_key(|(_, in_loop)| in_loop.iter().filter(|&&b| b).count());

        let mut def_block = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &i in blk.phis.iter().chain(&blk.body) {
                def_block[i as usize] = b;
            }
        }

        let non_trapping_pure = |inst: &super::Inst, types: &[TypeDef], funcs: &[Func]| -> bool {
            match &inst.op {
                Op::Bin(op, ..) => {
                    !matches!(op, Bin::UDiv | Bin::URem)
                        && (!matches!(op, Bin::SDiv)
                            || !matches!(types[inst.ty.0 as usize], TypeDef::Int(_)))
                }
                Op::Cmp(..) | Op::Cast(..) | Op::Select(..) | Op::Extract(..) => true,
                Op::Call(f, _) => {
                    let name = funcs[*f as usize].name.as_str();
                    let name = name.strip_prefix("dx.op.").unwrap_or(name);
                    name.starts_with("binary.")
                        || name.starts_with("unaryBits.")
                        || name == "annotateHandle"
                        || name == "createHandleFromBinding"
                }
                _ => false,
            }
        };

        let mut moved_any = false;
        for (h, in_loop) in loops {
            let outs: Vec<usize> = tree.preds[h]
                .iter()
                .copied()
                .filter(|&p| idom[p] != usize::MAX && !in_loop[p])
                .collect();
            let [pre] = outs[..] else {
                continue;
            };
            if !matches!(self.blocks[pre].term, Some(Term::Br(t)) if t == h) {
                continue;
            }
            // Only hoist loads/heap-handles from the unconditional prefix of the
            // loop before any side effect or lane-sensitive op (store, barrier,
            // discard, wave op) so speculation never crosses them.
            let mut must_exec_order = Vec::new();
            let mut in_must = vec![false; n];
            let mut cur = h;
            while !in_must[cur] {
                in_must[cur] = true;
                must_exec_order.push(cur);
                match self.blocks[cur].term {
                    Some(Term::Br(next)) if in_loop[next] => cur = next,
                    _ => break,
                }
            }
            let loop_blocks: Vec<usize> = tree
                .order
                .iter()
                .copied()
                .filter(|&b| in_loop[b])
                .collect();
            loop {
                let mut must_before_effect = vec![0usize; n];
                for &mb in &must_exec_order {
                    let body = &self.blocks[mb].body;
                    if let Some(pos) = body.iter().position(|&i| {
                        matches!(
                            self.class(&effects, &host_handles, ro_classes, i, false),
                            Effect::Writes | Effect::Lanes
                        )
                    }) {
                        must_before_effect[mb] = pos;
                        break;
                    }
                    must_before_effect[mb] = body.len();
                }
                let mut moved = false;
                for &b in &loop_blocks {
                    let body = std::mem::take(&mut self.blocks[b].body);
                    let mut kept = Vec::with_capacity(body.len());
                    let safe_prefix = if in_must[b] { must_before_effect[b] } else { 0 };
                    for (idx, i) in body.into_iter().enumerate() {
                        let inst = &self.insts[i as usize];
                        let pure =
                            self.class(&effects, &host_handles, ro_classes, i, false) == Effect::Pure;
                        let safe =
                            idx < safe_prefix || non_trapping_pure(inst, &self.types, &self.funcs);
                        let mut inv = pure && safe;
                        if inv {
                            for_each_operand(&inst.op, |v| {
                                if let V::Inst(d) = v {
                                    let db = def_block[d as usize];
                                    if db >= n || in_loop[db] || !dominates(pre, db) {
                                        inv = false;
                                    }
                                }
                            });
                        }
                        if inv {
                            self.blocks[pre].body.push(i);
                            def_block[i as usize] = pre;
                            moved = true;
                            moved_any = true;
                        } else {
                            kept.push(i);
                        }
                    }
                    self.blocks[b].body = kept;
                }
                if !moved {
                    break;
                }
            }
        }
        moved_any
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    fn drop_dead_insts(&mut self) {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead(&mut self) {
        self.drop_dead_insts();
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// Removes immediately adjacent covered `dx.op.barrier` calls exposed after
    /// [`Self::drop_dead`] deletes dead loads between them.
    fn drop_adjacent_barriers(&mut self) {
        let effects = self.effects();
        let barrier_mode = |m: &Module, i: u32| -> Option<u64> {
            if !m.is_void(m.insts[i as usize].ty) {
                return None;
            }
            let Op::Call(f, args) = &m.insts[i as usize].op else {
                return None;
            };
            if m.funcs[*f as usize].name != "dx.op.barrier"
                || args.len() != 2
                || !m.int_k(args[0]).is_some_and(|(_, op)| op == 80)
            {
                return None;
            }
            m.int_k(args[1]).map(|(_, mode)| mode)
        };
        let mut kept = Vec::new();
        for b in 0..self.blocks.len() {
            let body = std::mem::take(&mut self.blocks[b].body);
            kept.clear();
            let mut prev: Option<u64> = None;
            for i in body {
                if let Some(mode) = barrier_mode(self, i) {
                    if prev.is_some_and(|p| (p & mode) == mode) {
                        continue;
                    }
                    prev = Some(mode);
                } else {
                    let pure = match &self.insts[i as usize].op {
                        Op::Load(_)
                        | Op::Store(..)
                        | Op::AtomicRmw(..)
                        | Op::CmpXchg(..)
                        | Op::Phi(_) => false,
                        Op::Call(f, _) => {
                            effects[*f as usize] == Effect::Pure
                                && self.funcs[*f as usize].attr == Some(Attr::ReadNone)
                        }
                        _ => true,
                    };
                    if !pure {
                        prev = None;
                    }
                }
                kept.push(i);
            }
            self.blocks[b].body = std::mem::take(&mut kept);
        }
    }

    fn simplify_exact_lower(
        &mut self,
        i: u32,
        kb: &[(u64, u64)],
        wave_size: Option<u32>,
        effects: &mut Vec<Effect>,
        changed: &mut bool,
    ) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        let op = self.insts[i as usize].op.clone();
        match op {
            Op::Bin(bin @ (Bin::LShr | Bin::AShr), V::Inst(inner), amt) => {
                let bits = self.int_bits(ty)?;
                let (b_amt, k) = self.int_k(amt)?;
                if b_amt != bits || (k as u32) >= bits {
                    return None;
                }
                let k = k as u32;
                let Op::Bin(Bin::Shl, x, amt2) = self.insts[inner as usize].op else {
                    return None;
                };
                if amt != amt2 {
                    return None;
                }
                if k == 0 {
                    return Some(x);
                }
                let (zx, ox) = self.known_bits_of(kb, x);
                let all = mask(bits);
                if bin == Bin::LShr {
                    let hi = all & !mask(bits - k);
                    if (zx & hi) == hi {
                        return Some(x);
                    }
                } else {
                    let top = all & !mask(bits - k - 1);
                    if (zx & top) == top || (ox & top) == top {
                        return Some(x);
                    }
                }
                None
            }
            Op::Bin(Bin::Add, a, b) => {
                if let V::Inst(sa) = a
                    && let Op::Bin(Bin::Sub, x, k) = self.insts[sa as usize].op
                    && k == b
                {
                    return Some(x);
                }
                if let V::Inst(sb) = b
                    && let Op::Bin(Bin::Sub, x, k) = self.insts[sb as usize].op
                    && k == a
                {
                    return Some(x);
                }
                if let (V::Inst(s1), V::Inst(s2)) = (a, b)
                    && let (&Op::Select(c1, x1, y1), &Op::Select(c2, x2, y2)) =
                        (&self.insts[s1 as usize].op, &self.insts[s2 as usize].op)
                    && c1 == c2
                {
                    let is_mbcnt_sum = |zero_v: V, sub_v: V, base_v: V, k_v: V| -> Option<V> {
                        let (_, zval) = self.int_k(zero_v)?;
                        if zval != 0 {
                            return None;
                        }
                        let V::Inst(si) = sub_v else {
                            return None;
                        };
                        if let Op::Bin(Bin::Sub, lane, k2) = self.insts[si as usize].op
                            && lane == base_v
                            && k2 == k_v
                        {
                            Some(base_v)
                        } else {
                            None
                        }
                    };
                    if let Some(lane) = is_mbcnt_sum(x1, y1, x2, y2)
                        .or_else(|| is_mbcnt_sum(x2, y2, x1, y1))
                    {
                        return Some(lane);
                    }
                }
                None
            }
            Op::Call(f, args)
                if wave_size == Some(32)
                    && self.funcs[f as usize].name == "dx.op.waveReadLaneAt.i32"
                    && args.len() == 3 =>
            {
                let V::Inst(ff_idx) = args[2] else {
                    return None;
                };
                let Op::Call(ff_fn, ff_args) = &self.insts[ff_idx as usize].op else {
                    return None;
                };
                if self.funcs[*ff_fn as usize].name != "dx.op.unaryBits.i32"
                    || ff_args.len() != 2
                    || !self.int_k(ff_args[0]).is_some_and(|(_, op)| op == 32)
                {
                    return None;
                }
                let V::Inst(ext_idx) = ff_args[1] else {
                    return None;
                };
                let Op::Extract(ballot_v, 0) = self.insts[ext_idx as usize].op else {
                    return None;
                };
                let V::Inst(bal_idx) = ballot_v else {
                    return None;
                };
                let Op::Call(bal_fn, bal_args) = &self.insts[bal_idx as usize].op else {
                    return None;
                };
                if self.funcs[*bal_fn as usize].name != "dx.op.waveActiveBallot"
                    || bal_args.len() != 2
                    || !self.int_k(bal_args[0]).is_some_and(|(_, op)| op == 116)
                    || !self.int_k(bal_args[1]).is_some_and(|(bits, c)| bits == 1 && c == 1)
                {
                    return None;
                }
                let val = args[1];
                let i32t = self.int(32);
                let fn_ty = self.func_ty(i32t, vec![i32t, i32t]);
                let V::Func(first_fn) =
                    self.function("dx.op.waveReadLaneFirst.i32", fn_ty, Some(Attr::NoUnwind), false)
                else {
                    unreachable!()
                };
                while effects.len() < self.funcs.len() {
                    effects.push(effect(&self.funcs[effects.len()]));
                }
                let op118 = self.i32(118);
                self.insts[i as usize].op = Op::Call(first_fn, vec![op118, val]);
                *changed = true;
                None
            }
            Op::Select(cond, t, f) => {
                let is_pos_zero_f32 = |v: V| -> bool {
                    matches!(v, V::Const(c) if matches!(self.consts.get(c as usize).map(|x| &x.1), Some(Const::Float(0))))
                };
                let is_any_zero_f32 = |v: V| -> bool {
                    matches!(v, V::Const(c) if matches!(self.consts.get(c as usize).map(|x| &x.1), Some(Const::Float(bits)) if (*bits & 0x7FFF_FFFF) == 0))
                };
                let strip_bitcast = |mut v: V| -> V {
                    for _ in 0..8 {
                        if let V::Inst(id) = v
                            && let Op::Cast(Cast::Bitcast, inner) = self.insts[id as usize].op
                        {
                            v = inner;
                        } else {
                            break;
                        }
                    }
                    v
                };
                // legacy_mul(x, x): select(fcmp oeq x, 0.0, mul x, x) -> mul x, x
                if is_pos_zero_f32(t)
                    && let V::Inst(mi) = f
                    && let Op::Bin(Bin::Mul, a, b) = self.insts[mi as usize].op
                    && a == b
                    && let V::Inst(ci) = cond
                {
                    let matches_zero_a = match self.insts[ci as usize].op {
                        Op::Cmp(pred::OEQ, ca, cz) => ca == a && is_any_zero_f32(cz),
                        Op::Bin(Bin::Or, V::Inst(c1), V::Inst(c2)) if c1 == c2 => {
                            matches!(self.insts[c1 as usize].op, Op::Cmp(pred::OEQ, ca, cz) if ca == a && is_any_zero_f32(cz))
                        }
                        _ => false,
                    };
                    if matches_zero_a {
                        return Some(f);
                    }
                }
                // max_min(max/min, x, x): signed-zero fixup selects x iff x is +-0, else binary(35/36, x, x).
                if let V::Inst(ri) = f
                    && let Op::Call(rf, rargs) = &self.insts[ri as usize].op
                    && self.funcs[*rf as usize].name == "dx.op.binary.f32"
                    && rargs.len() == 3
                    && self.int_k(rargs[0]).is_some_and(|(_, op)| op == 35 || op == 36)
                    && rargs[1] == rargs[2]
                    && strip_bitcast(t) == strip_bitcast(rargs[1])
                    && let V::Inst(ci) = cond
                    && let Op::Cmp(pred::EQ, either_masked, zero) = self.insts[ci as usize].op
                    && self.int_k(zero).is_some_and(|(_, z)| z == 0)
                    && let V::Inst(emi) = either_masked
                    && matches!(self.insts[emi as usize].op, Op::Bin(Bin::And, _, mask) if self.int_k(mask).is_some_and(|(_, m)| m == 0x7FFF_FFFF))
                {
                    return Some(f);
                }
                None
            }
            _ => None,
        }
    }

    /// Bypasses empty unconditional jump blocks (`b != 0`) when safe for `phi`s.
    fn simplify_empty_blocks(&mut self) -> bool {
        let mut any_changed = false;
        loop {
            let n = self.blocks.len();
            let reached = self.reached();
            let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                for &s in successors(self.blocks[b].term).iter() {
                    preds[s].push(b);
                }
            }
            let mut round_changed = false;
            for b in 1..n {
                if !reached[b]
                    || !self.blocks[b].phis.is_empty()
                    || !self.blocks[b].body.is_empty()
                {
                    continue;
                }
                let Some(Term::Br(target)) = self.blocks[b].term else {
                    continue;
                };
                if target == b || preds[b].is_empty() {
                    continue;
                }
                let has_phis = !self.blocks[target].phis.is_empty();
                let mut b_preds = preds[b].clone();
                b_preds.sort_unstable();
                b_preds.dedup();
                if b_preds.contains(&b) {
                    continue;
                }
                if has_phis {
                    let can = b_preds.iter().all(|&p| {
                        let both_arms = matches!(
                            self.blocks[p].term,
                            Some(Term::CondBr(_, t, f)) if t == b && f == b
                        );
                        !both_arms && !preds[target].contains(&p)
                    });
                    if !can {
                        continue;
                    }
                }
                for &p in &b_preds {
                    match self.blocks[p].term {
                        Some(Term::Br(t)) if t == b => {
                            self.blocks[p].term = Some(Term::Br(target));
                        }
                        Some(Term::CondBr(c, t, f)) => {
                            let nt = if t == b { target } else { t };
                            let nf = if f == b { target } else { f };
                            self.blocks[p].term = Some(if nt == nf {
                                Term::Br(nt)
                            } else {
                                Term::CondBr(c, nt, nf)
                            });
                        }
                        _ => {}
                    }
                    preds[target].push(p);
                }
                if has_phis {
                    for &phi in &self.blocks[target].phis {
                        if let Op::Phi(inc) = &mut self.insts[phi as usize].op {
                            let mut next = Vec::with_capacity(inc.len() + b_preds.len());
                            for &(v, from) in inc.iter() {
                                if from == b {
                                    for &p in &b_preds {
                                        next.push((v, p));
                                    }
                                } else {
                                    next.push((v, from));
                                }
                            }
                            *inc = next;
                        }
                    }
                }
                preds[target].retain(|&x| x != b);
                self.blocks[b].term = None;
                round_changed = true;
                any_changed = true;
                break;
            }
            if !round_changed {
                break;
            }
        }
        any_changed
    }

    /// Eliminates stores to non-escaping `addrspace(3)` slots whose index
    /// intervals never overlap any read or atomic in the shader.
    fn drop_dead_lds_stores(&mut self, threads: Option<[u32; 3]>) -> bool {
        let tree = self.dominator_tree();
        let escaped = self.escaped_globals(&tree.order);
        let has_shared = self
            .globals
            .iter()
            .enumerate()
            .any(|(g, gl)| gl.space == 3 && gl.init.is_none() && !escaped[g]);
        if !has_shared {
            return false;
        }
        let mut ranges: Vec<Option<(u64, u64)>> = vec![None; self.insts.len()];
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                ranges[i as usize] = self.lds_index_range(i, &ranges, threads);
            }
        }
        let range_of = |v: V| -> Option<(u64, u64)> {
            match v {
                V::Inst(i) => ranges.get(i as usize).copied().flatten(),
                V::Const(_) => self
                    .int_k(v)
                    .and_then(|(_, x)| u32::try_from(x).ok())
                    .map(|x| (u64::from(x), u64::from(x))),
                _ => None,
            }
        };
        let gep_slot = |m: &Module, ptr: V| -> Option<(u32, Option<(u64, u64)>)> {
            let V::Inst(gi) = ptr else {
                return None;
            };
            let Op::Gep(_, V::Global(g), idx) = &m.insts[gi as usize].op else {
                return None;
            };
            if m.globals[*g as usize].space != 3 || escaped[*g as usize] {
                return None;
            }
            let valid = match idx.as_slice() {
                [zero, slot] => m.int_k(*zero).is_some_and(|(_, z)| z == 0).then_some(*slot),
                [slot] => Some(*slot),
                _ => None,
            };
            let slot = valid?;
            Some((*g, range_of(slot)))
        };
        let n_globals = self.globals.len();
        let mut unknown_read = vec![false; n_globals];
        let mut read_ranges: Vec<Vec<(u64, u64)>> = vec![Vec::new(); n_globals];
        let mut stores: Vec<(usize, u32, u32, Option<(u64, u64)>)> = Vec::new();
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                match &self.insts[i as usize].op {
                    Op::Load(ptr) => {
                        if let Some((g, r)) = gep_slot(self, *ptr) {
                            match r {
                                Some(iv) => read_ranges[g as usize].push(iv),
                                None => unknown_read[g as usize] = true,
                            }
                        } else if let (PtrRoot::SharedGlobal(g), _) = self.trace_ptr(*ptr, &escaped) {
                            unknown_read[g as usize] = true;
                        }
                    }
                    Op::AtomicRmw(_, ptr, _) | Op::CmpXchg(ptr, _, _) => {
                        if let Some((g, r)) = gep_slot(self, *ptr) {
                            match r {
                                Some(iv) => read_ranges[g as usize].push(iv),
                                None => unknown_read[g as usize] = true,
                            }
                        } else if let (PtrRoot::SharedGlobal(g), _) = self.trace_ptr(*ptr, &escaped) {
                            unknown_read[g as usize] = true;
                        }
                    }
                    Op::Store(ptr, _) => {
                        if let Some((g, r)) = gep_slot(self, *ptr) {
                            stores.push((b, i, g, r));
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut dead_stores: Vec<(usize, u32)> = Vec::new();
        for (b, i, g, sr) in stores {
            if unknown_read[g as usize] {
                continue;
            }
            let Some((slo, shi)) = sr else {
                continue;
            };
            let overlaps = read_ranges[g as usize]
                .iter()
                .any(|&(rlo, rhi)| !(shi < rlo || rhi < slo));
            if !overlaps {
                dead_stores.push((b, i));
            }
        }
        if dead_stores.is_empty() {
            return false;
        }
        for (b, inst_id) in dead_stores {
            self.blocks[b].body.retain(|&x| x != inst_id);
        }
        true
    }

    fn lds_index_range(
        &self,
        i: u32,
        ranges: &[Option<(u64, u64)>],
        threads: Option<[u32; 3]>,
    ) -> Option<(u64, u64)> {
        let bits = self.int_bits(self.insts[i as usize].ty)?;
        if bits != 32 {
            return None;
        }
        let r_of = |v: V| -> Option<(u64, u64)> {
            match v {
                V::Inst(idx) => ranges.get(idx as usize).copied().flatten(),
                V::Const(_) => self
                    .int_k(v)
                    .and_then(|(_, x)| u32::try_from(x).ok())
                    .map(|x| (u64::from(x), u64::from(x))),
                _ => None,
            }
        };
        match &self.insts[i as usize].op {
            Op::Bin(op, a, b) => match op {
                Bin::And => {
                    let mask_val = self.int_k(*b).or_else(|| self.int_k(*a))?;
                    let m = u64::from(mask_val.1 as u32);
                    let other = if self.int_k(*b).is_some() { *a } else { *b };
                    let (lo, hi) = r_of(other).unwrap_or((0, u64::from(u32::MAX)));
                    if lo == hi {
                        let v = lo & m;
                        Some((v, v))
                    } else {
                        Some((0, hi.min(m)))
                    }
                }
                Bin::LShr => {
                    let (lo, hi) = r_of(*a)?;
                    let (_, k) = self.int_k(*b)?;
                    let k = u32::try_from(k).ok().filter(|&k| k < 32)?;
                    Some((lo >> k, hi >> k))
                }
                Bin::Shl => {
                    let (lo, hi) = r_of(*a)?;
                    let (_, k) = self.int_k(*b)?;
                    let k = u32::try_from(k).ok().filter(|&k| k < 32)?;
                    if (hi << k) <= u64::from(u32::MAX) {
                        Some((lo << k, hi << k))
                    } else {
                        None
                    }
                }
                Bin::Add => {
                    let (alo, ahi) = r_of(*a)?;
                    let (blo, bhi) = r_of(*b)?;
                    if ahi + bhi <= u64::from(u32::MAX) {
                        Some((alo + blo, ahi + bhi))
                    } else {
                        None
                    }
                }
                Bin::Sub => {
                    let (alo, ahi) = r_of(*a)?;
                    let (blo, bhi) = r_of(*b)?;
                    (alo >= bhi).then(|| (alo - bhi, ahi - blo))
                }
                Bin::Xor | Bin::Or => {
                    let (_, ahi) = r_of(*a)?;
                    let (_, bhi) = r_of(*b)?;
                    let span = ahi | bhi;
                    let hi = if span == 0 {
                        0
                    } else {
                        (1u64 << (64 - span.leading_zeros())) - 1
                    };
                    Some((0, hi))
                }
                _ => None,
            },
            Op::Select(_, t, f) => {
                let (tlo, thi) = r_of(*t)?;
                let (flo, fhi) = r_of(*f)?;
                Some((tlo.min(flo), thi.max(fhi)))
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                if name == "dx.op.flattenedThreadIdInGroup.i32" {
                    let [x, y, z] = threads?;
                    let total = u64::from(x).checked_mul(u64::from(y))?.checked_mul(u64::from(z))?;
                    (total > 0 && total <= u64::from(u32::MAX)).then(|| (0, total - 1))
                } else if name == "dx.op.threadIdInGroup.i32"
                    && let Some((_, comp)) = args.get(1).copied().and_then(|c| self.int_k(c))
                    && (0..3).contains(&comp)
                {
                    let dim = u64::from(threads?[comp as usize]);
                    (dim > 0).then(|| (0, dim - 1))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Eliminates TGSM-only `dx.op.barrier(80, 9)` calls that cannot order
    /// any `(read/write, write)` or `(write, read/write)` pair across any path.
    fn drop_orphaned_tgsm_barriers(&mut self) -> bool {
        let mut removed_any = false;
        loop {
            let n = self.blocks.len();
            let reached = self.reached();
            let tree = self.dominator_tree();
            let escaped = self.escaped_globals(&tree.order);
            let effects = self.effects();
            let barrier_mode = |m: &Module, i: u32| -> Option<u64> {
                if !m.is_void(m.insts[i as usize].ty) {
                    return None;
                }
                let Op::Call(f, args) = &m.insts[i as usize].op else {
                    return None;
                };
                if m.funcs[*f as usize].name != "dx.op.barrier"
                    || args.len() != 2
                    || !m.int_k(args[0]).is_some_and(|(_, op)| op == 80)
                {
                    return None;
                }
                m.int_k(args[1]).map(|(_, mode)| mode)
            };
            // Per instruction: (is_tgsm_read, is_tgsm_write, is_any_barrier)
            let tgsm_access = |m: &Module, i: u32| -> (bool, bool, Option<u64>) {
                if let Some(mode) = barrier_mode(m, i) {
                    return (false, false, Some(mode));
                }
                match &m.insts[i as usize].op {
                    Op::Load(ptr) => match m.trace_ptr(*ptr, &escaped).0 {
                        PtrRoot::SharedGlobal(_) | PtrRoot::Unknown => (true, false, None),
                        PtrRoot::PrivateGlobal(_) | PtrRoot::ConstGlobal(_) => (false, false, None),
                    },
                    Op::Store(ptr, _) => match m.trace_ptr(*ptr, &escaped).0 {
                        PtrRoot::SharedGlobal(_) | PtrRoot::Unknown => (false, true, None),
                        PtrRoot::PrivateGlobal(_) | PtrRoot::ConstGlobal(_) => (false, false, None),
                    },
                    Op::AtomicRmw(_, ptr, _) | Op::CmpXchg(ptr, _, _) => {
                        match m.trace_ptr(*ptr, &escaped).0 {
                            PtrRoot::SharedGlobal(_) | PtrRoot::Unknown => (true, true, None),
                            PtrRoot::PrivateGlobal(_) | PtrRoot::ConstGlobal(_) => {
                                (false, false, None)
                            }
                        }
                    }
                    Op::Call(f, _) if effects[*f as usize] == Effect::Writes => {
                        match write_kind(&m.funcs[*f as usize]) {
                            WriteKind::OutputOnly | WriteKind::ResourceMemory => {
                                (false, false, None)
                            }
                            WriteKind::Barrier | WriteKind::All => (true, true, None),
                        }
                    }
                    _ => (false, false, None),
                }
            };
            let mut gen_in = vec![(false, false); n];
            let mut kill_bar = vec![false; n];
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                for &i in &self.blocks[b].body {
                    let (r, w, bar) = tgsm_access(self, i);
                    if bar.is_some() {
                        gen_in[b] = (false, false);
                        kill_bar[b] = true;
                    } else {
                        gen_in[b].0 |= r;
                        gen_in[b].1 |= w;
                    }
                }
            }
            // Forward: (read_before, write_before) reaching block entry / exit without barrier.
            let mut fwd_in = vec![(false, false); n];
            let mut fwd_out = vec![(false, false); n];
            loop {
                let mut ch = false;
                for &b in &tree.order {
                    let mut inp = (false, false);
                    for &p in &tree.preds[b] {
                        inp.0 |= fwd_out[p].0;
                        inp.1 |= fwd_out[p].1;
                    }
                    let out = if kill_bar[b] {
                        gen_in[b]
                    } else {
                        (inp.0 | gen_in[b].0, inp.1 | gen_in[b].1)
                    };
                    if inp != fwd_in[b] || out != fwd_out[b] {
                        fwd_in[b] = inp;
                        fwd_out[b] = out;
                        ch = true;
                    }
                }
                if !ch {
                    break;
                }
            }
            // Backward: (read_after, write_after) reachable from block exit / entry without barrier.
            let mut gen_out = vec![(false, false); n];
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                for &i in self.blocks[b].body.iter().rev() {
                    let (r, w, bar) = tgsm_access(self, i);
                    if bar.is_some() {
                        gen_out[b] = (false, false);
                    } else {
                        gen_out[b].0 |= r;
                        gen_out[b].1 |= w;
                    }
                }
            }
            let mut bwd_in = vec![(false, false); n];
            let mut bwd_out = vec![(false, false); n];
            loop {
                let mut ch = false;
                for &b in tree.order.iter().rev() {
                    let mut out = (false, false);
                    for &s in successors(self.blocks[b].term).iter() {
                        out.0 |= bwd_in[s].0;
                        out.1 |= bwd_in[s].1;
                    }
                    let inp = if kill_bar[b] {
                        gen_out[b]
                    } else {
                        (out.0 | gen_out[b].0, out.1 | gen_out[b].1)
                    };
                    if out != bwd_out[b] || inp != bwd_in[b] {
                        bwd_out[b] = out;
                        bwd_in[b] = inp;
                        ch = true;
                    }
                }
                if !ch {
                    break;
                }
            }
            // Remove the first redundant TGSM-only barrier (mode 9 = SYNC_THREAD_GROUP | TGSM).
            let mut victim: Option<(usize, u32)> = None;
            'outer: for &b in &tree.order {
                let body = &self.blocks[b].body;
                let mut prefix = Vec::with_capacity(body.len());
                let mut state = fwd_in[b];
                for &i in body {
                    prefix.push(state);
                    let (r, w, bar) = tgsm_access(self, i);
                    if bar.is_some() {
                        state = (false, false);
                    } else {
                        state.0 |= r;
                        state.1 |= w;
                    }
                }
                let mut after = bwd_out[b];
                for (pos, &i) in body.iter().enumerate().rev() {
                    let (r, w, bar) = tgsm_access(self, i);
                    if bar == Some(9) {
                        let (r_before, w_before) = prefix[pos];
                        let (r_after, w_after) = after;
                        let no_raw_waw = !w_before || !(r_after || w_after);
                        let no_war = !r_before || !w_after;
                        if no_raw_waw && no_war {
                            victim = Some((b, i));
                            break 'outer;
                        }
                    }
                    if bar.is_some() {
                        after = (false, false);
                    } else {
                        after.0 |= r;
                        after.1 |= w;
                    }
                }
            }
            match victim {
                Some((b, inst_id)) => {
                    self.blocks[b].body.retain(|&x| x != inst_id);
                    removed_any = true;
                }
                None => break,
            }
        }
        removed_any
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                for_each_operand(&inst.op, |v| u.int64 |= wide(self.type_of(v)));
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("wave") || name.starts_with("quad") {
                    u.wave_ops = true;
                } else if name == "createHandleFromHeap" {
                    match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    }
                } else if name.starts_with("atomic") && name.ends_with(".i64") {
                    u.atomic64 = true;
                } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                    u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                        |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                    );
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `main` with one block and a function of each kind of effect.
    struct Kit {
        m: Module,
        b: usize,
        pure: V,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let pure = m.function("dx.op.binary.i32", fty, Some(Attr::ReadNone), false);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            pure,
            reads,
            writes,
        }
    }

    fn body(m: &Module, b: usize) -> usize {
        m.blocks[b].body.len()
    }

    #[test]
    fn unread_results_without_effect_are_dropped() {
        let Kit {
            mut m,
            b,
            pure,
            reads,
            writes,
        } = kit();
        let (one, two) = (m.i32(1), m.i32(2));
        let used = m.call(b, reads, vec![one, two]);
        let dead = m.call(b, reads, vec![two, one]);
        let chain = m.bin(b, Bin::Add, dead, one);
        let _unread = m.call(b, pure, vec![chain, two]);
        // A store's result is unread and stays, with what it reads.
        let kept = m.bin(b, Bin::Add, used, two);
        m.call(b, writes, vec![kept, one]);
        m.terminate(b, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(body(&m, b), 3, "the load, the add and the store");
        m.write();
    }

    #[test]
    fn branch_conditions_and_phi_cycles() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let (zero, one) = (m.i32(0), m.i32(1));
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        // A counter that decides the branch, and a register that only
        // feeds itself round the loop.
        let count = m.phi(head, i32t);
        let idle = m.phi(head, i32t);
        let next = m.bin(head, Bin::Add, count, one);
        let idle_next = m.call(head, reads, vec![idle, one]);
        let more = m.cmp(head, pred::IULT, next, one);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(count, vec![(zero, b), (next, head)]);
        m.set_phi(idle, vec![(zero, b), (idle_next, head)]);
        m.call(exit, writes, vec![zero, one]);
        m.terminate(exit, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(m.blocks[head].phis.len(), 1, "the counter");
        assert_eq!(body(&m, head), 2, "the step and the test");
        assert_eq!(body(&m, exit), 1);
        m.write();
    }

    #[test]
    fn wave_operations_have_no_effect_of_their_own() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let first = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let barrier =
            k.m.function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
        let one = k.m.i32(1);
        k.m.call(k.b, first, vec![one, one]);
        k.m.call(k.b, barrier, vec![one, one]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(DEAD);
        assert_eq!(body(&k.m, k.b), 1, "the barrier");
        // The declarations nothing calls any more are gone, and the call
        // that stayed names its function by the new number.
        let names: Vec<&str> = k.m.funcs.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["main", "dx.op.barrier"]);
        let Op::Call(f, _) = k.m.insts[k.m.blocks[k.b].body[0] as usize].op else {
            panic!("a call");
        };
        assert_eq!(k.m.funcs[f as usize].name, "dx.op.barrier");
        k.m.write();
    }

    /// The operands of each store left in block `b`.
    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn constants_and_identities_fold() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (zero, one, all) = (m.i32(0), m.i32(1), m.i32(u32::MAX));
        let x = m.call(b, reads, vec![one, one]);
        // x + 0, -1 & x, x >> 0, x * 1, x | x: all x.
        let a = m.bin(b, Bin::Add, x, zero);
        let a = m.bin(b, Bin::And, all, a);
        let a = m.bin(b, Bin::LShr, a, zero);
        let a = m.bin(b, Bin::Mul, a, one);
        let a = m.bin(b, Bin::Or, a, a);
        // There and back.
        let f = m.cast(b, Cast::Bitcast, a, f32t);
        let a = m.cast(b, Cast::Bitcast, f, i32t);
        // Constants: (262168 >> 16) & 127 = 4, 7 & 31 = 7, -8 >>s 1 = -4.
        let k = m.i32(262168);
        let sixteen = m.i32(16);
        let k = m.bin(b, Bin::LShr, k, sixteen);
        let k127 = m.i32(127);
        let k = m.bin(b, Bin::And, k, k127);
        let minus8 = m.i32(-8i32 as u32);
        let s = m.bin(b, Bin::AShr, minus8, one);
        // A shift by the width is left alone.
        let k32 = m.i32(32);
        let wide = m.bin(b, Bin::Shl, one, k32);
        // A select between a value and itself, and on a constant.
        let c = m.cmp(b, pred::IULT, zero, one);
        let sel = m.select(b, c, a, wide);
        let same = m.select(b, c, sel, sel);
        m.call(b, writes, vec![same, k]);
        m.call(b, writes, vec![s, wide]);
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | DEAD);
        assert_eq!(body(&m, b), 4, "the read, the wide shift and two stores");
        let four = m.i32(4);
        let minus4 = m.i32(-4i32 as u32);
        let stores = stores(&m, b);
        assert_eq!(stores, [vec![x, four], vec![minus4, wide]]);
        m.write();
    }

    #[test]
    fn float_arithmetic_is_not_folded() {
        let Kit {
            mut m, b, writes, ..
        } = kit();
        let f32t = m.float();
        let fty = m.func_ty(f32t, vec![f32t, f32t]);
        let input = m.function("dx.op.loadInput.f32", fty, Some(Attr::ReadNone), false);
        let (zero, one, two) = (m.f32(0), m.f32(1.0f32.to_bits()), m.f32(2.0f32.to_bits()));
        let x = m.call(b, input, vec![zero, zero]);
        let y = m.call(b, input, vec![one, one]);
        let a = m.bin(b, Bin::Add, x, zero);
        let p = m.bin(b, Bin::Mul, a, one);
        // The same sum the other way round is another instruction.
        let xy = m.bin(b, Bin::Add, x, y);
        let yx = m.bin(b, Bin::Add, y, x);
        // Constants compare here: 1 < 2, and nothing equals a NaN.
        let nan = m.f32(f32::NAN.to_bits());
        let lt = m.cmp(b, pred::OLT, one, two);
        let eq = m.cmp(b, pred::OEQ, nan, nan);
        let une = m.cmp(b, pred::UNE, nan, one);
        let sel = m.select(b, lt, xy, yx);
        let sel = m.select(b, eq, p, sel);
        let sel = m.select(b, une, sel, p);
        m.call(b, writes, vec![sel, p]);
        m.terminate(b, Term::Ret);
        m.optimise(ALL);
        // Two inputs, x + 0.0, * 1.0, x + y and the store: y + x and the
        // selects are gone.
        assert_eq!(body(&m, b), 6);
        assert_eq!(stores(&m, b), [[xy, p]]);
        m.write();
    }

    /// entry: `c = x < y`, branch to `then` or `other`, which join.
    struct Diamond {
        k: Kit,
        x: V,
        y: V,
        c: V,
        then: usize,
        other: usize,
        join: usize,
    }

    fn diamond() -> Diamond {
        let mut k = kit();
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![one, one]);
        let y = k.m.call(k.b, k.reads, vec![two, two]);
        let c = k.m.cmp(k.b, pred::IULT, x, y);
        let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(c, then, other));
        k.m.terminate(then, Term::Br(join));
        k.m.terminate(other, Term::Br(join));
        k.m.terminate(join, Term::Ret);
        Diamond {
            k,
            x,
            y,
            c,
            then,
            other,
            join,
        }
    }

    #[test]
    fn a_value_is_reused_below_its_block_and_not_beside_it() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    pure,
                    writes,
                    ..
                },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        // The entry's value again in a branch; a branch's value again in
        // the other branch and in the join (neither is on every path).
        let top = m.call(b, pure, vec![x, y]);
        m.call(b, writes, vec![top, top]);
        let again = m.call(then, pure, vec![x, y]);
        let side = m.bin(then, Bin::Add, y, x);
        m.call(then, writes, vec![again, side]);
        let beside = m.bin(other, Bin::Add, x, y);
        m.call(other, writes, vec![beside, beside]);
        let after = m.bin(join, Bin::Add, x, y);
        m.call(join, writes, vec![after, after]);
        m.optimise(REUSE);
        assert_eq!(stores(&m, then), [[top, side]]);
        assert_eq!(body(&m, then), 2);
        assert_eq!(body(&m, other), 2);
        assert_eq!(body(&m, join), 2);
        m.write();
    }

    #[test]
    fn a_branch_taken_says_what_its_condition_is() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        // Behind the branch: the condition again (a guard), its opposite
        // comparison, and a guarded write.
        let guard = m.bin(then, Bin::And, c, d);
        let old = m.select(then, guard, x, y);
        let not = m.cmp(then, pred::IUGE, x, y);
        let new = m.select(then, not, y, old);
        m.call(then, writes, vec![new, new]);
        let kept = m.select(other, c, x, y);
        m.call(other, writes, vec![kept, kept]);
        // After the join nothing is known.
        let open = m.select(join, c, x, y);
        m.call(join, writes, vec![open, open]);
        m.optimise(FOLD | FACTS);
        // then: select(d, x, y) and the store; other: y is stored.
        assert_eq!(body(&m, then), 2);
        let V::Inst(sel) = stores(&m, then)[0][0] else {
            panic!()
        };
        assert!(matches!(m.insts[sel as usize].op, Op::Select(g, a, z) if (g, a, z) == (d, x, y)));
        assert_eq!(stores(&m, other), [[y, y]]);
        assert_eq!(body(&m, join), 2);
        let _ = both;
        m.write();

        // Both terms of an `and` that held hold behind it.
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            ..
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        let (inner, out) = (m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(both, inner, out));
        let a = m.select(inner, c, x, y);
        let z = m.select(inner, d, a, y);
        m.call(inner, writes, vec![z, z]);
        m.terminate(inner, Term::Br(out));
        // Where the `and` did not hold either term may.
        let w = m.select(out, d, x, y);
        m.call(out, writes, vec![w, w]);
        m.terminate(out, Term::Ret);
        m.optimise(FOLD | FACTS);
        assert_eq!(stores(&m, inner), [[x, x]]);
        assert_eq!(body(&m, out), 2);
        m.write();
    }

    #[test]
    fn a_branch_on_a_constant_goes_one_way() {
        let Diamond {
            k: Kit {
                mut m, b, writes, ..
            },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let i32t = m.int(32);
        // Behind the branch the same test again: its other side is never
        // run, and the join behind it has one value.
        let (deep, never, meet) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(then, Term::CondBr(c, deep, never));
        m.terminate(deep, Term::Br(meet));
        m.call(never, writes, vec![y, y]);
        m.terminate(never, Term::Br(meet));
        let p = m.phi(meet, i32t);
        m.set_phi(p, vec![(x, deep), (y, never)]);
        m.call(meet, writes, vec![p, p]);
        m.terminate(meet, Term::Br(join));
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(p, meet), (y, other)]);
        m.call(join, writes, vec![q, q]);
        m.optimise(ALL);
        assert!(matches!(m.blocks[then].term, Some(Term::Br(t)) if t == deep));
        assert_eq!(stores(&m, meet), [[x, x]]);
        assert!(m.blocks[meet].phis.is_empty());
        assert_eq!(body(&m, never), 0, "emptied: nothing reaches it");
        let Op::Phi(incoming) = &m.insts[m.blocks[join].phis[0] as usize].op else {
            panic!()
        };
        assert_eq!(incoming, &vec![(x, meet), (y, other)]);
        let _ = b;
        m.write();
    }

    #[test]
    fn a_read_is_reused_within_its_block_until_a_store() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            then,
            ..
        } = diamond();
        let i32t = m.int(32);
        // The entry reads (1, 1) for x: again in the entry it is x; in the
        // next block it is read again.
        let one = m.i32(1);
        let again = m.call(b, reads, vec![one, one]);
        m.call(b, writes, vec![again, y]);
        let after = m.call(b, reads, vec![one, one]);
        let twice = m.call(b, reads, vec![one, one]);
        let sum = m.bin(b, Bin::Add, after, twice);
        m.call(b, writes, vec![sum, sum]);
        let below = m.call(then, reads, vec![one, one]);
        m.call(then, writes, vec![below, below]);
        // A constant buffer cannot change: one load for the function.
        let cfty = m.func_ty(i32t, vec![i32t, i32t]);
        let cb = m.function(
            "dx.op.cbufferLoadLegacy.i32",
            cfty,
            Some(Attr::ReadOnly),
            false,
        );
        let top = m.call(b, cb, vec![one, one]);
        m.call(b, writes, vec![top, top]);
        let under = m.call(then, cb, vec![one, one]);
        m.call(then, writes, vec![under, under]);
        m.optimise(REUSE | LOADS);
        let stores = stores(&m, b);
        assert_eq!(stores[0], [x, y], "the second read is the first");
        let V::Inst(sum) = stores[1][0] else { panic!() };
        assert!(
            matches!(m.insts[sum as usize].op, Op::Bin(Bin::Add, a, z) if a == after && z == after),
            "read again after the store, once"
        );
        assert_eq!(stores[2], [top, top]);
        assert_eq!(
            super::tests::stores(&m, then),
            [vec![below, below], vec![top, top]]
        );
        m.write();
    }

    #[test]
    fn a_join_of_one_value_and_two_equal_joins() {
        let Diamond {
            k: Kit { mut m, writes, .. },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        let i32t = m.int(32);
        let one = m.phi(join, i32t);
        m.set_phi(one, vec![(x, then), (x, other)]);
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (y, other)]);
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(y, other), (x, then)]);
        m.call(join, writes, vec![one, p]);
        let sum = m.bin(join, Bin::Add, p, q);
        m.call(join, writes, vec![sum, q]);
        m.optimise(FOLD | REUSE);
        assert_eq!(
            m.blocks[join].phis,
            [match p {
                V::Inst(i) => i,
                _ => unreachable!(),
            }]
        );
        let stores = stores(&m, join);
        assert_eq!(stores[0], [x, p]);
        assert_eq!(stores[1][1], p);
        m.write();
    }

    // ---- the passes against an interpreter, on random programs ----

    /// Runs `m` on `inputs`: the stores it makes, in order (and how it
    /// ended). Reads a value before its definition ran: a panic.
    fn run(m: &Module, inputs: &[u32]) -> Vec<(String, Vec<u64>)> {
        let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
        let mut memory = [0u64; 16];
        let mut trace = Vec::new();
        let eval = |vals: &[Option<u64>], v: V| -> u64 {
            match v {
                V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
                V::Const(c) => {
                    match (&m.consts[c as usize].1, m.int_bits(m.consts[c as usize].0)) {
                        (Const::Int(x), Some(bits)) => *x as u64 & mask(bits),
                        (Const::Float(bits), _) => u64::from(*bits),
                        _ => 0,
                    }
                }
                _ => panic!("a global or function as a value"),
            }
        };
        let (mut b, mut from) = (0usize, usize::MAX);
        for _ in 0..4000 {
            let blk = &m.blocks[b];
            // Joins take their values together, before any is assigned.
            let joined: Vec<(u32, u64)> = blk
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(incoming) = &m.insts[p as usize].op else {
                        panic!("a join")
                    };
                    let v = incoming
                        .iter()
                        .find(|x| x.1 == from)
                        .expect("a value for the edge taken");
                    (p, eval(&vals, v.0))
                })
                .collect();
            for (p, x) in joined {
                vals[p as usize] = Some(x);
            }
            for &i in &blk.body {
                let inst = &m.insts[i as usize];
                let bits = m.int_bits(inst.ty);
                let float = |x: u64| f32::from_bits(x as u32);
                let r = match &inst.op {
                    Op::Bin(op, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        match bits {
                            Some(bits) => {
                                let r = match op {
                                    Bin::Add => x.wrapping_add(y),
                                    Bin::Sub => x.wrapping_sub(y),
                                    Bin::Mul => x.wrapping_mul(y),
                                    Bin::And => x & y,
                                    Bin::Or => x | y,
                                    Bin::Xor => x ^ y,
                                    Bin::Shl => x << y,
                                    Bin::LShr => x >> y,
                                    Bin::AShr => (signed(bits, x) >> y) as u64,
                                    _ => panic!("no divisions here"),
                                };
                                r & mask(bits)
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                let r = match op {
                                    Bin::Add => x + y,
                                    Bin::Sub => x - y,
                                    _ => x * y,
                                };
                                u64::from(r.to_bits())
                            }
                        }
                    }
                    Op::Cmp(p, x, y) => {
                        let wide = m.int_bits(m.type_of(*x));
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let holds = match wide {
                            Some(bits) => {
                                let (sx, sy) = (signed(bits, x), signed(bits, y));
                                match *p {
                                    pred::EQ => x == y,
                                    pred::NE => x != y,
                                    pred::IUGT => x > y,
                                    pred::IUGE => x >= y,
                                    pred::IULT => x < y,
                                    pred::IULE => x <= y,
                                    pred::SGT => sx > sy,
                                    pred::SGE => sx >= sy,
                                    pred::SLT => sx < sy,
                                    _ => sx <= sy,
                                }
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                if x.is_nan() || y.is_nan() {
                                    p & 8 != 0
                                } else {
                                    (p & 1 != 0 && x == y)
                                        || (p & 2 != 0 && x > y)
                                        || (p & 4 != 0 && x < y)
                                }
                            }
                        };
                        u64::from(holds)
                    }
                    Op::Select(c, t, f) => {
                        if eval(&vals, *c) != 0 {
                            eval(&vals, *t)
                        } else {
                            eval(&vals, *f)
                        }
                    }
                    Op::Cast(op, x) => {
                        let from_bits = m.int_bits(m.type_of(*x));
                        let x = eval(&vals, *x);
                        match (op, from_bits, bits) {
                            (Cast::Bitcast, _, _) => x,
                            (Cast::ZExt, _, _) => x,
                            (Cast::SExt, Some(f), Some(t)) => signed(f, x) as u64 & mask(t),
                            (Cast::Trunc, _, Some(t)) => x & mask(t),
                            _ => panic!("a cast the generator does not make"),
                        }
                    }
                    Op::Call(f, args) => {
                        let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                        let name = m.funcs[*f as usize].name.as_str();
                        match name {
                            "dx.op.loadInput.i32" => {
                                u64::from(inputs[(a[0] ^ a[1]) as usize % inputs.len()])
                            }
                            "dx.op.binary.i32" => a[0].min(a[1]),
                            "dx.op.cbufferLoadLegacy.i32" => u64::from(
                                inputs[a[0] as usize % inputs.len()].rotate_left(a[1] as u32 & 31),
                            ),
                            "dx.op.bufferLoad.i32" => memory[(a[0] ^ a[1]) as usize % 16],
                            "dx.op.waveReadLaneFirst.i32" => a[0] ^ a[1],
                            _ => {
                                memory[a[0] as usize % 16] = a[1];
                                trace.push((name.to_owned(), a));
                                0
                            }
                        }
                    }
                    _ => panic!("an instruction the generator does not make"),
                };
                vals[i as usize] = Some(r);
            }
            from = b;
            b = match blk.term.expect("a terminator") {
                Term::Ret => {
                    trace.push(("ret".into(), Vec::new()));
                    return trace;
                }
                Term::Br(t) => t,
                Term::CondBr(c, t, f) => {
                    if eval(&vals, c) != 0 {
                        t
                    } else {
                        f
                    }
                }
            };
        }
        trace.push(("still running".into(), Vec::new()));
        trace
    }

    /// A random structured program over a few registers, as the lowering
    /// makes them: every register joined at every join, conditions tested
    /// again behind their branch, values computed again.
    struct Gen {
        k: Kit,
        rng: u64,
        regs: Vec<V>,
        conds: Vec<V>,
        cur: usize,
        input: V,
        table: V,
        wave: V,
        /// The operands of the block's last read (to read the place again,
        /// and to store to it).
        last: Option<(V, V)>,
    }

    impl Gen {
        fn next(&mut self, n: u64) -> u64 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            (self.rng >> 11) % n
        }

        fn reg(&mut self) -> V {
            let n = self.next(self.regs.len() as u64) as usize;
            self.regs[n]
        }

        /// A register or a small constant.
        fn value(&mut self) -> V {
            match self.next(4) {
                0 => {
                    let k = [0u32, 1, 2, 31, u32::MAX, 0x8000_0000, 7][self.next(7) as usize];
                    self.k.m.i32(k)
                }
                _ => self.reg(),
            }
        }

        fn cond(&mut self) -> V {
            let c = self.cur;
            let made = match self.next(6) {
                0 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    return self.conds[n];
                }
                1 if self.conds.len() > 1 => {
                    let (a, b) = (
                        self.next(self.conds.len() as u64),
                        self.next(self.conds.len() as u64),
                    );
                    let op = [Bin::And, Bin::Or, Bin::Xor][self.next(3) as usize];
                    self.k
                        .m
                        .bin(c, op, self.conds[a as usize], self.conds[b as usize])
                }
                2 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    let t = self.k.m.bool(true);
                    self.k.m.bin(c, Bin::Xor, self.conds[n], t)
                }
                _ => {
                    let p = pred::EQ + self.next(10) as u8;
                    let (x, y) = (self.reg(), self.value());
                    self.k.m.cmp(c, p, x, y)
                }
            };
            self.conds.push(made);
            made
        }

        fn statement(&mut self) {
            let c = self.cur;
            let d = self.next(self.regs.len() as u64) as usize;
            let i32t = self.k.m.int(32);
            let f32t = self.k.m.float();
            let r = match self.next(14) {
                0..=3 => {
                    let op = [Bin::Add, Bin::Sub, Bin::Mul, Bin::And, Bin::Or, Bin::Xor]
                        [self.next(6) as usize];
                    let (x, y) = (self.value(), self.value());
                    self.k.m.bin(c, op, x, y)
                }
                4 => {
                    let op = [Bin::Shl, Bin::LShr, Bin::AShr][self.next(3) as usize];
                    let x = self.value();
                    let by = self.next(32) as u32;
                    let by = self.k.m.i32(by);
                    self.k.m.bin(c, op, x, by)
                }
                5 | 6 => {
                    // A guarded write: the old value where the guard fails.
                    let g = self.cond();
                    let x = self.value();
                    self.k.m.select(self.cur, g, x, self.regs[d])
                }
                7 => {
                    let (x, y) = (self.value(), self.value());
                    let f = [self.k.pure, self.input, self.table, self.wave][self.next(4) as usize];
                    self.k.m.call(c, f, vec![x, y])
                }
                8 | 9 => {
                    let again = self.next(2) == 0;
                    let (x, y) = match self.last {
                        Some(last) if again => last,
                        _ => (self.value(), self.value()),
                    };
                    self.last = Some((x, y));
                    self.k.m.call(c, self.k.reads, vec![x, y])
                }
                10 => {
                    // A store, half the time to the place read last.
                    let (mut x, y) = (self.value(), self.value());
                    let there = self.next(2) == 0;
                    if let Some((a, b)) = self.last
                        && there
                    {
                        x = self.k.m.bin(c, Bin::Xor, a, b);
                    }
                    self.k.m.call(c, self.k.writes, vec![x, y]);
                    return;
                }
                11 => {
                    // Float arithmetic, read back as bits.
                    let (x, y) = (self.value(), self.value());
                    let (x, y) = (
                        self.k.m.cast(c, Cast::Bitcast, x, f32t),
                        self.k.m.cast(c, Cast::Bitcast, y, f32t),
                    );
                    let op = [Bin::Add, Bin::Sub, Bin::Mul][self.next(3) as usize];
                    let f = self.k.m.bin(c, op, x, y);
                    if self.next(2) == 0 {
                        let p = self.next(16) as u8;
                        let t = self.k.m.cmp(c, p, f, y);
                        self.conds.push(t);
                    }
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
                12 => {
                    let g = self.cond();
                    self.k.m.cast(self.cur, Cast::ZExt, g, i32t)
                }
                _ => {
                    let x = self.value();
                    let f = self.k.m.cast(c, Cast::Bitcast, x, f32t);
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
            };
            self.regs[d] = r;
        }

        fn code(&mut self, depth: u32) {
            for _ in 0..1 + self.next(6) {
                match self.next(8) {
                    0 | 1 if depth > 0 => self.branch(depth - 1),
                    2 if depth > 0 => self.repeat(depth - 1),
                    _ => self.statement(),
                }
            }
        }

        /// if / else, every register joined.
        fn branch(&mut self, depth: u32) {
            let c = self.cond();
            let i32t = self.k.m.int(32);
            let (then, other, join) = (
                self.k.m.new_block(),
                self.k.m.new_block(),
                self.k.m.new_block(),
            );
            self.k.m.terminate(self.cur, Term::CondBr(c, then, other));
            let (before, known) = (self.regs.clone(), self.conds.len());
            self.cur = then;
            self.last = None;
            self.code(depth);
            let (then_regs, then_end) = (std::mem::replace(&mut self.regs, before), self.cur);
            self.k.m.terminate(then_end, Term::Br(join));
            self.conds.truncate(known);
            self.cur = other;
            self.last = None;
            if self.next(3) != 0 {
                self.code(depth);
            }
            let other_end = self.cur;
            self.k.m.terminate(other_end, Term::Br(join));
            self.conds.truncate(known);
            for (r, &t) in then_regs.iter().enumerate() {
                let p = self.k.m.phi(join, i32t);
                self.k
                    .m
                    .set_phi(p, vec![(t, then_end), (self.regs[r], other_end)]);
                self.regs[r] = p;
            }
            self.cur = join;
            self.last = None;
        }

        /// A loop that runs at most a few times, every register joined at
        /// its head.
        fn repeat(&mut self, depth: u32) {
            let i32t = self.k.m.int(32);
            let (head, exit) = (self.k.m.new_block(), self.k.m.new_block());
            let before = self.cur;
            self.k.m.terminate(before, Term::Br(head));
            let entering = self.regs.clone();
            let joins: Vec<V> = (0..self.regs.len())
                .map(|_| self.k.m.phi(head, i32t))
                .collect();
            let count = self.k.m.phi(head, i32t);
            self.regs = joins.clone();
            let known = self.conds.len();
            self.cur = head;
            self.last = None;
            self.code(depth);
            let one = self.k.m.i32(1);
            let next = self.k.m.bin(self.cur, Bin::Add, count, one);
            let limit = 1 + self.next(3) as u32;
            let limit = self.k.m.i32(limit);
            let mut more = self.k.m.cmp(self.cur, pred::IULT, next, limit);
            if self.next(2) == 0 {
                let c = self.cond();
                more = self.k.m.bin(self.cur, Bin::And, more, c);
            }
            let latch = self.cur;
            self.k.m.terminate(latch, Term::CondBr(more, head, exit));
            for (r, &p) in joins.iter().enumerate() {
                self.k
                    .m
                    .set_phi(p, vec![(entering[r], before), (self.regs[r], latch)]);
            }
            let zero = self.k.m.i32(0);
            self.k.m.set_phi(count, vec![(zero, before), (next, latch)]);
            self.conds.truncate(known);
            self.cur = exit;
            self.last = None;
        }
    }

    fn random_program(seed: u64) -> Module {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let input =
            k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let table = k.m.function(
            "dx.op.cbufferLoadLegacy.i32",
            fty,
            Some(Attr::ReadOnly),
            false,
        );
        let wave = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let b = k.b;
        let mut g = Gen {
            k,
            rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            regs: Vec::new(),
            conds: Vec::new(),
            cur: b,
            input,
            table,
            wave,
            last: None,
        };
        for r in 0..5 {
            let (x, y) = (g.k.m.i32(r), g.k.m.i32(r * 3));
            let v = g.k.m.call(b, input, vec![x, y]);
            g.regs.push(v);
        }
        g.code(3);
        g.code(2);
        // Every register is read at the end.
        for r in 0..g.regs.len() {
            let at = g.k.m.i32(r as u32);
            g.k.m.call(g.cur, g.k.writes, vec![at, g.regs[r]]);
        }
        g.k.m.terminate(g.cur, Term::Ret);
        g.k.m
    }

    #[test]
    fn every_pass_leaves_what_random_programs_store() {
        let mut removed = 0;
        for seed in 1..=400u64 {
            let plain = random_program(seed);
            let inputs: Vec<Vec<u32>> = (0..6u32)
                .map(|n| {
                    (0..7u32)
                        .map(|i| match n {
                            0 => 0,
                            1 => i,
                            2 => u32::MAX - i,
                            _ => {
                                (seed as u32 ^ n)
                                    .wrapping_mul(0x9E37_79B9)
                                    .rotate_left(i * 5)
                                    ^ (i << 28)
                            }
                        })
                        .collect()
                })
                .collect();
            let expected: Vec<_> = inputs.iter().map(|i| run(&plain, i)).collect();
            let written: usize = plain
                .blocks
                .iter()
                .map(|b| b.body.len() + b.phis.len())
                .sum();
            for passes in [
                DEAD,
                FOLD,
                REUSE,
                FACTS,
                LOADS,
                FOLD | FACTS,
                FOLD | REUSE | DEAD,
                ALL,
            ] {
                let mut m = random_program(seed);
                m.optimise(passes);
                for (i, want) in inputs.iter().zip(&expected) {
                    assert_eq!(&run(&m, i), want, "seed {seed}, passes {passes}");
                }
                if passes == ALL {
                    let left: usize = m.blocks.iter().map(|b| b.body.len() + b.phis.len()).sum();
                    removed += written - left;
                }
                m.write();
            }
        }
        // The programs are of the wasteful kind: the passes find work.
        assert!(removed > 4000, "{removed} instructions removed");
    }

    #[test]
    fn every_new_opt_preserves_what_random_programs_store() {
        for seed in 1..=400u64 {
            let plain = random_program(seed);
            let inputs: Vec<Vec<u32>> = (0..6u32)
                .map(|n| {
                    (0..7u32)
                        .map(|i| match n {
                            0 => 0,
                            1 => i,
                            2 => u32::MAX - i,
                            _ => {
                                (seed as u32 ^ n)
                                    .wrapping_mul(0x9E37_79B9)
                                    .rotate_left(i * 5)
                                    ^ (i << 28)
                            }
                        })
                        .collect()
                })
                .collect();
            let expected: Vec<_> = inputs.iter().map(|i| run(&plain, i)).collect();
            for extra in [
                0,
                EXTRA_EXT_FOLD,
                EXTRA_MEM_FWD,
                EXTRA_BARRIERS,
                EXTRA_MODULE,
            ] {
                let mut m = random_program(seed);
                m.optimise_with(ALL, extra, true, true, true);
                for (i, want) in inputs.iter().zip(&expected) {
                    assert_eq!(&run(&m, i), want, "seed {seed}, extra {extra}");
                }
                m.write();
            }
        }
    }

    #[test]
    fn host_tables_pure_reuses_loads_across_writes() {
        use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_STRIDES};
        let build = |host_tables: bool| -> usize {
            let mut m = Module::default();
            let i32t = m.int(32);
            let i8t = m.int(8);
            let i1t = m.int(1);
            let f32t = m.float();
            let void = m.void();
            let handle = m.named_struct("dx.types.Handle", vec![]);
            let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let props_ty = m.named_struct("dx.types.ResProps", vec![i32t, i32t]);
            let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let fty_create = m.func_ty(handle, vec![i32t, bind_ty, i32t, i1t]);
            let create_f = m.function("dx.op.createHandleFromBinding", fty_create, Some(Attr::ReadNone), false);
            let fty_ann = m.func_ty(handle, vec![i32t, handle, props_ty]);
            let ann_f = m.function("dx.op.annotateHandle", fty_ann, Some(Attr::ReadNone), false);
            let fty_raw = m.func_ty(res_ret, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            let raw_f = m.function("dx.op.rawBufferLoad.f32", fty_raw, Some(Attr::ReadOnly), false);
            let fty_store = m.func_ty(void, vec![i32t, i32t]);
            let store_f = m.function("dx.op.bufferStore.i32", fty_store, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);
            let b = m.new_block();
            let s = m.i32(u32::from(SLOT_STRIDES));
            let sp = m.i32(u32::from(ROOT_CBV_SPACE));
            let k0 = m.i8(0);
            let bind = m.aggregate(bind_ty, &[s, s, sp, k0]);
            let op_bind = m.i32(217);
            let f_false = m.bool(false);
            let h0 = m.call(b, create_f, vec![op_bind, bind, s, f_false]);
            let k11 = m.i32(11);
            let kz = m.i32(0);
            let props = m.aggregate(props_ty, &[k11, kz]);
            let op_ann = m.i32(216);
            let h = m.call(b, ann_f, vec![op_ann, h0, props]);
            let args = vec![
                m.i32(139),
                h,
                m.i32(16),
                m.undef(i32t),
                m.i8(1),
                m.i32(4),
            ];
            let l1 = m.call(b, raw_f, args.clone());
            let e1 = m.extract(b, l1, 0);
            let x1 = m.cast(b, Cast::Bitcast, e1, i32t);
            m.call(b, store_f, vec![kz, x1]);
            let l2 = m.call(b, raw_f, args);
            let e2 = m.extract(b, l2, 0);
            let x2 = m.cast(b, Cast::Bitcast, e2, i32t);
            let sum = m.bin(b, Bin::Add, x1, x2);
            let k1 = m.i32(1);
            m.call(b, store_f, vec![k1, sum]);
            m.terminate(b, Term::Ret);
            m.optimise_with(ALL, 0, host_tables, false, false);
            m.blocks[b]
                .body
                .iter()
                .filter(|&&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if V::Func(*f) == raw_f))
                .count()
        };
        assert_eq!(build(false), 2);
        assert_eq!(build(true), 1);
    }

    #[test]
    fn known_bits_elides_redundant_umin_and_masks() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty_inp = m.func_ty(i32t, vec![i32t, i32t]);
        let inp_f = m.function("dx.op.loadInput.i32", fty_inp, Some(Attr::ReadNone), false);
        let fty_bin = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let umin_f = m.function("dx.op.binary.i32", fty_bin, Some(Attr::ReadNone), false);
        let fty_store = m.func_ty(void, vec![i32t, i32t]);
        let store_f = m.function("dx.op.bufferStore.i32", fty_store, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let kz = m.i32(0);
        let k40 = m.i32(40);
        let kff = m.i32(0xFF);
        let k4095 = m.i32(4095);
        let k3ff = m.i32(0x3FF);
        let x = m.call(b, inp_f, vec![kz, kz]);
        let m1 = m.bin(b, Bin::And, x, kff);
        let clamped = m.call(b, umin_f, vec![k40, m1, k4095]);
        let m2 = m.bin(b, Bin::And, clamped, k3ff);
        m.call(b, store_f, vec![kz, m2]);
        m.terminate(b, Term::Ret);
        m.optimise_with(ALL, 0, false, false, true);
        let has_umin = m.blocks[b]
            .body
            .iter()
            .any(|&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.binary.i32"));
        assert!(!has_umin, "redundant UMin(x & 0xFF, 4095) should be removed");
        let and_count = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(&m.insts[i as usize].op, Op::Bin(Bin::And, ..)))
            .count();
        assert_eq!(and_count, 1, "redundant outer mask & 0x3FF should be removed");
    }

    #[test]
    fn licm_hoists_invariant_cbuffer_load() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let handle = m.named_struct("dx.types.Handle", vec![]);
        let cbuf_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32t, i32t, i32t, i32t]);
        let fty_cbuf = m.func_ty(cbuf_ret, vec![i32t, handle, i32t]);
        let cbuf_f = m.function("dx.op.cbufferLoadLegacy.i32", fty_cbuf, Some(Attr::ReadOnly), false);
        let fty_store = m.func_ty(void, vec![i32t, i32t]);
        let store_f = m.function("dx.op.bufferStore.i32", fty_store, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let pre = m.new_block();
        let head = m.new_block();
        let exit = m.new_block();
        let (kz, k1, k3, k4, k59) = (m.i32(0), m.i32(1), m.i32(3), m.i32(4), m.i32(59));
        let uh = m.undef(handle);
        m.terminate(pre, Term::Br(head));
        let idx = m.phi(head, i32t);
        let acc = m.phi(head, i32t);
        let cb = m.call(head, cbuf_f, vec![k59, uh, k3]);
        let w = m.extract(head, cb, 0);
        let acc_next = m.bin(head, Bin::Add, acc, w);
        let next = m.bin(head, Bin::Add, idx, k1);
        let cond = m.cmp(head, pred::IULT, next, k4);
        m.set_phi(idx, vec![(kz, pre), (next, head)]);
        m.set_phi(acc, vec![(kz, pre), (acc_next, head)]);
        m.terminate(head, Term::CondBr(cond, head, exit));
        m.call(exit, store_f, vec![kz, acc_next]);
        m.terminate(exit, Term::Ret);
        m.optimise_with(ALL, 0, false, true, false);
        let in_pre = m.blocks[pre]
            .body
            .iter()
            .any(|&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if V::Func(*f) == cbuf_f));
        let in_head = m.blocks[head]
            .body
            .iter()
            .any(|&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if V::Func(*f) == cbuf_f));
        assert!(in_pre && !in_head, "invariant cbufferLoadLegacy should hoist to preheader");
    }

    #[test]
    fn narrow64_truncs_eliminates_int64() {
        let build = |narrow: bool| -> (Module, Vec<Vec<u32>>) {
            let mut m = Module::default();
            let i32t = m.int(32);
            let i64t = m.int(64);
            let void = m.void();
            let fty_inp = m.func_ty(i32t, vec![i32t, i32t]);
            let inp_f = m.function("dx.op.loadInput.i32", fty_inp, Some(Attr::ReadNone), false);
            let fty_store = m.func_ty(void, vec![i32t, i32t]);
            let store_f = m.function("dx.op.bufferStore.i32", fty_store, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);
            let b = m.new_block();
            let (k0, k1, k2, k3) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
            let k32_64 = m.int_const(i64t, 32);
            let k4_64 = m.int_const(i64t, 4);
            let a = m.call(b, inp_f, vec![k0, k0]);
            let bv = m.call(b, inp_f, vec![k0, k1]);
            let lo = m.call(b, inp_f, vec![k0, k2]);
            let hi = m.call(b, inp_f, vec![k0, k3]);
            let a64 = m.cast(b, Cast::ZExt, a, i64t);
            let b64 = m.cast(b, Cast::ZExt, bv, i64t);
            let mul = m.bin(b, Bin::Mul, a64, b64);
            let lo64 = m.cast(b, Cast::ZExt, lo, i64t);
            let hi64 = m.cast(b, Cast::ZExt, hi, i64t);
            let hi_sh = m.bin(b, Bin::Shl, hi64, k32_64);
            let pair = m.bin(b, Bin::Or, lo64, hi_sh);
            let sum = m.bin(b, Bin::Add, mul, pair);
            let low32 = m.cast(b, Cast::Trunc, sum, i32t);
            let shifted = m.bin(b, Bin::LShr, pair, k4_64);
            let sh32 = m.cast(b, Cast::Trunc, shifted, i32t);
            m.call(b, store_f, vec![k0, low32]);
            m.call(b, store_f, vec![k1, sh32]);
            m.terminate(b, Term::Ret);
            let inputs = vec![vec![7, 13, 0x1234_5678, 0x9ABC_DEF0]];
            m.optimise_with(ALL, 0, false, false, narrow);
            (m, inputs)
        };
        let (off, inputs) = build(false);
        let (on, _) = build(true);
        assert!(off.usage().int64);
        assert!(!on.usage().int64, "64-bit math/shift with 32-bit truncs should drop int64");
        assert_eq!(run(&on, &inputs[0]), run(&off, &inputs[0]));
    }

    #[test]
    fn licm_does_not_speculate_loads_or_hoist_past_side_effects() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i1t = m.int(1);
        let void = m.void();
        let handle = m.named_struct("dx.types.Handle", vec![]);
        let cbuf_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32t, i32t, i32t, i32t]);
        let fty_cbuf = m.func_ty(cbuf_ret, vec![i32t, handle, i32t]);
        let cbuf_f = m.function("dx.op.cbufferLoadLegacy.i32", fty_cbuf, Some(Attr::ReadOnly), false);
        let fty_dim = m.func_ty(cbuf_ret, vec![i32t, handle, i32t]);
        let dim_f = m.function("dx.op.getDimensions", fty_dim, Some(Attr::ReadOnly), false);
        let fty_heap = m.func_ty(handle, vec![i32t, i32t, i1t, i1t]);
        let heap_f = m.function("dx.op.createHandleFromHeap", fty_heap, Some(Attr::ReadNone), false);
        let fty_discard = m.func_ty(void, vec![i32t, i1t]);
        let discard_f = m.function("dx.op.discard", fty_discard, Some(Attr::NoUnwind), false);
        let fty_store = m.func_ty(void, vec![i32t, i32t]);
        let store_f = m.function("dx.op.bufferStore.i32", fty_store, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let pre = m.new_block();
        let head = m.new_block();
        let body = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();
        let (kz, k1, k3, k4, k59, k72, k82, k218) = (
            m.i32(0),
            m.i32(1),
            m.i32(3),
            m.i32(4),
            m.i32(59),
            m.i32(72),
            m.i32(82),
            m.i32(218),
        );
        let uh = m.undef(handle);
        let f_false = m.bool(false);
        m.terminate(pre, Term::Br(head));

        let idx = m.phi(head, i32t);
        let acc = m.phi(head, i32t);
        // Header: discard before a heap handle + cbuffer load (must NOT hoist past discard).
        m.call(head, discard_f, vec![k82, f_false]);
        let h_after = m.call(head, heap_f, vec![k218, kz, f_false, f_false]);
        let cb_after = m.call(head, cbuf_f, vec![k59, uh, k3]);
        let cond_enter = m.cmp(head, pred::IULT, idx, k4);
        m.terminate(head, Term::CondBr(cond_enter, body, exit));

        // Conditional loop body: cbufferLoadLegacy / getDimensions / integer SDiv must NOT speculate.
        let cb_cond = m.call(body, cbuf_f, vec![k59, uh, k3]);
        let dim_cond = m.call(body, dim_f, vec![k72, uh, kz]);
        let w1 = m.extract(body, cb_cond, 0);
        let w2 = m.extract(body, dim_cond, 0);
        let q = m.bin(body, Bin::SDiv, w1, kz);
        let sum_body = m.bin(body, Bin::Add, w2, q);
        m.terminate(body, Term::Br(latch));

        let w_after = m.extract(latch, cb_after, 0);
        let acc_next = m.bin(latch, Bin::Add, acc, sum_body);
        let acc_next = m.bin(latch, Bin::Add, acc_next, w_after);
        let next = m.bin(latch, Bin::Add, idx, k1);
        m.set_phi(idx, vec![(kz, pre), (next, latch)]);
        m.set_phi(acc, vec![(kz, pre), (acc_next, latch)]);
        m.terminate(latch, Term::Br(head));

        let _ = h_after;
        m.call(exit, store_f, vec![kz, acc]);
        m.terminate(exit, Term::Ret);

        m.optimise_with(ALL, 0, false, true, false);
        assert!(
            m.blocks[pre].body.is_empty(),
            "no load, handle, or integer SDiv should hoist past discard or out of conditional loop body: {:?}",
            m.blocks[pre].body
        );
    }

    #[test]
    fn narrow64_preserves_live_high_words_sext_and_tight_umin() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i64t = m.int(64);
        let void = m.void();
        let fty_inp = m.func_ty(i32t, vec![i32t, i32t]);
        let inp_f = m.function("dx.op.loadInput.i32", fty_inp, Some(Attr::ReadNone), false);
        let fty_bin = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let umin_f = m.function("dx.op.binary.i32", fty_bin, Some(Attr::ReadNone), false);
        let fty_store = m.func_ty(void, vec![i32t, i32t]);
        let store_f = m.function("dx.op.bufferStore.i32", fty_store, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let (k0, k1, k40, k100, kff) = (m.i32(0), m.i32(1), m.i32(40), m.i32(100), m.i32(0xFF));
        let k32_64 = m.int_const(i64t, 32);
        let k4_64 = m.int_const(i64t, 4);
        let a = m.call(b, inp_f, vec![k0, k0]);
        let bv = m.call(b, inp_f, vec![k0, k1]);
        // 1) Address add across 4 GiB where high word IS read via (sum >> 32).
        let a64 = m.cast(b, Cast::ZExt, a, i64t);
        let b64 = m.cast(b, Cast::ZExt, bv, i64t);
        let sum = m.bin(b, Bin::Add, a64, b64);
        let lo32 = m.cast(b, Cast::Trunc, sum, i32t);
        let hi_sh = m.bin(b, Bin::LShr, sum, k32_64);
        let hi32 = m.cast(b, Cast::Trunc, hi_sh, i32t);
        // 2) Sign extension shifted right before truncating to 32 bits.
        let s64 = m.cast(b, Cast::SExt, a, i64t);
        let s_sh = m.bin(b, Bin::LShr, s64, k4_64);
        let s32 = m.cast(b, Cast::Trunc, s_sh, i32t);
        // 3) UMin(x & 0xFF, 100): bound 100 < max(255), so UMin MUST remain.
        let masked = m.bin(b, Bin::And, a, kff);
        let clamped = m.call(b, umin_f, vec![k40, masked, k100]);
        // 4) Negative / NaN-bit input tested with signed SLT against 0 must remain.
        let neg_cmp = m.cmp(b, pred::SLT, masked, k0);
        let neg_ext = m.cast(b, Cast::ZExt, neg_cmp, i32t);
        m.call(b, store_f, vec![k0, lo32]);
        m.call(b, store_f, vec![k1, hi32]);
        m.call(b, store_f, vec![k40, s32]);
        m.call(b, store_f, vec![k100, clamped]);
        m.call(b, store_f, vec![kff, neg_ext]);
        m.terminate(b, Term::Ret);

        let inputs = [
            vec![0xFFFF_FFF0, 0x0000_0020],
            vec![0x8000_0001, 0xFFFF_FFFF],
            vec![0x7FC0_0000, 0x0000_0001],
        ];
        let mut expected = Vec::new();
        for inp in &inputs {
            expected.push(run(&m, inp));
        }
        m.optimise_with(ALL, 0, false, false, true);
        let has_umin = m.blocks[b]
            .body
            .iter()
            .any(|&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if V::Func(*f) == umin_f));
        assert!(has_umin, "UMin(x & 0xFF, 100) must NOT be elided");
        for (inp, want) in inputs.iter().zip(&expected) {
            assert_eq!(&run(&m, inp), want);
        }
    }

    #[test]
    fn host_tables_pure_leaves_title_srvs_non_pure_and_respects_cond_branches() {
        use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_STRIDES};
        let mut m = Module::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i1t = m.int(1);
        let f32t = m.float();
        let void = m.void();
        let handle = m.named_struct("dx.types.Handle", vec![]);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResProps", vec![i32t, i32t]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let fty_create = m.func_ty(handle, vec![i32t, bind_ty, i32t, i1t]);
        let create_f = m.function("dx.op.createHandleFromBinding", fty_create, Some(Attr::ReadNone), false);
        let fty_ann = m.func_ty(handle, vec![i32t, handle, props_ty]);
        let ann_f = m.function("dx.op.annotateHandle", fty_ann, Some(Attr::ReadNone), false);
        let fty_raw = m.func_ty(res_ret, vec![i32t, handle, i32t, i32t, i8t, i32t]);
        let raw_f = m.function("dx.op.rawBufferLoad.f32", fty_raw, Some(Attr::ReadOnly), false);
        let fty_store = m.func_ty(void, vec![i32t, i32t]);
        let store_f = m.function("dx.op.bufferStore.i32", fty_store, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let pre = m.new_block();
        let head = m.new_block();
        let body = m.new_block();
        let exit = m.new_block();
        let (kz, k1, k4, k11, op_raw, op_ann, op_bind, align4, mask1, undef_i32) = (
            m.i32(0),
            m.i32(1),
            m.i32(4),
            m.i32(11),
            m.i32(139),
            m.i32(216),
            m.i32(217),
            m.i32(4),
            m.i8(1),
            m.undef(i32t),
        );
        let sp = m.i32(u32::from(ROOT_CBV_SPACE));
        let k0 = m.i8(0);
        let f_false = m.bool(false);

        // Title SRV at slot 0 in ROOT_CBV_SPACE.
        let bind_title = m.aggregate(bind_ty, &[kz, kz, sp, k0]);
        let h_t0 = m.call(pre, create_f, vec![op_bind, bind_title, kz, f_false]);
        let props = m.aggregate(props_ty, &[k11, kz]);
        let h_title = m.call(pre, ann_f, vec![op_ann, h_t0, props]);

        // Host table at SLOT_STRIDES.
        let s = m.i32(u32::from(SLOT_STRIDES));
        let bind_host = m.aggregate(bind_ty, &[s, s, sp, k0]);
        let h_h0 = m.call(pre, create_f, vec![op_bind, bind_host, s, f_false]);
        let h_host = m.call(pre, ann_f, vec![op_ann, h_h0, props]);

        // Two reads of title SRV separated by a store in `pre` must NOT merge.
        let t_args = vec![op_raw, h_title, kz, undef_i32, mask1, align4];
        let l1 = m.call(pre, raw_f, t_args.clone());
        let e1 = m.extract(pre, l1, 0);
        let x1 = m.cast(pre, Cast::Bitcast, e1, i32t);
        m.call(pre, store_f, vec![kz, x1]);
        let l2 = m.call(pre, raw_f, t_args);
        let e2 = m.extract(pre, l2, 0);
        let x2 = m.cast(pre, Cast::Bitcast, e2, i32t);
        m.call(pre, store_f, vec![k1, x2]);
        m.terminate(pre, Term::Br(head));

        let idx = m.phi(head, i32t);
        let cond = m.cmp(head, pred::IULT, idx, k4);
        m.terminate(head, Term::CondBr(cond, body, exit));

        // Conditional host table load inside loop body must NOT speculate to `pre`.
        let h_args = vec![op_raw, h_host, kz, undef_i32, mask1, align4];
        let lh = m.call(body, raw_f, h_args);
        let eh = m.extract(body, lh, 0);
        let xh = m.cast(body, Cast::Bitcast, eh, i32t);
        m.call(body, store_f, vec![k1, xh]);
        let next = m.bin(body, Bin::Add, idx, k1);
        m.set_phi(idx, vec![(kz, pre), (next, body)]);
        m.terminate(body, Term::Br(head));

        m.terminate(exit, Term::Ret);
        m.optimise_with(ALL, 0, true, true, false);
        let pre_loads = m.blocks[pre]
            .body
            .iter()
            .filter(|&&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if V::Func(*f) == raw_f))
            .count();
        let body_loads = m.blocks[body]
            .body
            .iter()
            .filter(|&&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if V::Func(*f) == raw_f))
            .count();
        assert_eq!(pre_loads, 2, "title SRV loads across a store must not merge");
        assert_eq!(body_loads, 1, "conditional host-table load must not hoist out of loop");
    }

    #[test]
    fn extended_fold_algebraic_bitwise_shifts_and_strength_reduction() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let (k0, k1, k2, k3, k4, k5, k6, k8, k16, k20, k32) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(4),
            m.i32(5),
            m.i32(6),
            m.i32(8),
            m.i32(16),
            m.i32(20),
            m.i32(32),
        );
        let x = m.call(b, reads, vec![k1, k1]);
        let y = m.call(b, reads, vec![k2, k2]);

        let sub_self = m.bin(b, Bin::Sub, x, x);
        let xor_self = m.bin(b, Bin::Xor, x, x);
        let xc = m.bin(b, Bin::Xor, x, k5);
        let xcc = m.bin(b, Bin::Xor, xc, k5);
        let add1 = m.bin(b, Bin::Add, x, k3);
        let add2 = m.bin(b, Bin::Add, add1, k4);
        let add_cancel = m.bin(b, Bin::Sub, add1, k3);
        let sub1 = m.bin(b, Bin::Sub, x, k3);
        let sub2 = m.bin(b, Bin::Sub, sub1, k4);
        let wrap_hi = m.i32(u32::MAX);
        let wrap1 = m.bin(b, Bin::Add, x, wrap_hi);
        let wrap_zero = m.bin(b, Bin::Add, wrap1, k1);
        let m0f = m.i32(0x0F);
        let m3c = m.i32(0x3C);
        let and1 = m.bin(b, Bin::And, x, m0f);
        let and2 = m.bin(b, Bin::And, and1, m3c);
        let or1 = m.bin(b, Bin::Or, x, m0f);
        let or2 = m.bin(b, Bin::Or, or1, m3c);
        let shl1 = m.bin(b, Bin::Shl, x, k3);
        let shl2 = m.bin(b, Bin::Shl, shl1, k4);
        let lshr1 = m.bin(b, Bin::LShr, x, k5);
        let lshr2 = m.bin(b, Bin::LShr, lshr1, k6);
        let shl_ov1 = m.bin(b, Bin::Shl, x, k20);
        let shl_ov2 = m.bin(b, Bin::Shl, shl_ov1, k20);
        let bad_sh = m.bin(b, Bin::Shl, x, k32);
        let bad_sh2 = m.bin(b, Bin::Shl, bad_sh, k1);
        let mul_p2 = m.bin(b, Bin::Mul, x, k8);
        let udiv_p2 = m.bin(b, Bin::UDiv, x, k8);
        let urem_p2 = m.bin(b, Bin::URem, x, k16);
        let urem_1 = m.bin(b, Bin::URem, x, k1);
        let mul_6 = m.bin(b, Bin::Mul, y, k6);
        let sdiv_8 = m.bin(b, Bin::SDiv, y, k8);
        let udiv_0 = m.bin(b, Bin::UDiv, y, k0);
        let urem_0 = m.bin(b, Bin::URem, y, k0);

        for (p, q) in [
            (sub_self, xor_self),
            (xcc, add_cancel),
            (add2, sub2),
            (wrap_zero, and2),
            (or2, shl2),
            (lshr2, shl_ov2),
            (bad_sh2, mul_p2),
            (udiv_p2, urem_p2),
            (urem_1, mul_6),
            (sdiv_8, udiv_0),
            (urem_0, k0),
        ] {
            m.call(b, writes, vec![p, q]);
        }
        m.terminate(b, Term::Ret);
        m.optimise_extra(FOLD | DEAD, EXTRA_EXT_FOLD);

        let st = stores(&m, b);
        assert_eq!(st[0], [k0, k0], "x - x and x ^ x fold to 0");
        assert_eq!(st[1], [x, x], "(x ^ c) ^ c and (x + c) - c fold to x");
        assert_eq!(st[3][0], x, "(x + 0xFFFF_FFFF) + 1 wraps to x");
        assert_eq!(st[5][1], k0, "(x << 20) << 20 folds to 0");
        assert_eq!(st[8][0], k0, "x %u 1 folds to 0");

        let k7 = m.i32(7);
        let k11 = m.i32(11);
        let k15 = m.i32(15);
        let k0c = m.i32(0x0C);
        let k3f = m.i32(0x3F);
        let inst_op = |v: V| match v {
            V::Inst(id) => m.insts[id as usize].op.clone(),
            other => panic!("expected inst, got {other:?}"),
        };
        assert!(matches!(inst_op(st[2][0]), Op::Bin(Bin::Add, a, c) if a == x && c == k7));
        assert!(matches!(inst_op(st[2][1]), Op::Bin(Bin::Sub, a, c) if a == x && c == k7));
        assert!(matches!(inst_op(st[3][1]), Op::Bin(Bin::And, a, c) if a == x && c == k0c));
        assert!(matches!(inst_op(st[4][0]), Op::Bin(Bin::Or, a, c) if a == x && c == k3f));
        assert!(matches!(inst_op(st[4][1]), Op::Bin(Bin::Shl, a, c) if a == x && c == k7));
        assert!(matches!(inst_op(st[5][0]), Op::Bin(Bin::LShr, a, c) if a == x && c == k11));
        assert!(matches!(inst_op(st[6][0]), Op::Bin(Bin::Shl, a, c) if a == bad_sh && c == k1));
        assert!(matches!(inst_op(st[6][1]), Op::Bin(Bin::Shl, a, c) if a == x && c == k3));
        assert!(matches!(inst_op(st[7][0]), Op::Bin(Bin::LShr, a, c) if a == x && c == k3));
        assert!(matches!(inst_op(st[7][1]), Op::Bin(Bin::And, a, c) if a == x && c == k15));
        assert!(matches!(inst_op(st[8][1]), Op::Bin(Bin::Mul, a, c) if a == y && c == k6));
        assert!(matches!(inst_op(st[9][0]), Op::Bin(Bin::SDiv, a, c) if a == y && c == k8));
        assert!(matches!(inst_op(st[9][1]), Op::Bin(Bin::UDiv, a, c) if a == y && c == k0));
        assert!(matches!(inst_op(st[10][0]), Op::Bin(Bin::URem, a, c) if a == y && c == k0));
        m.write();
    }

    #[test]
    fn compare_select_zext_fold_and_nan_safety() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (k0, k1, k2, k10, k20, k30) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(10),
            m.i32(20),
            m.i32(30),
        );
        let (t, f) = (m.bool(true), m.bool(false));
        let x = m.call(b, reads, vec![k1, k1]);
        let y = m.call(b, reads, vec![k2, k2]);
        let xf = m.cast(b, Cast::Bitcast, x, f32t);
        let yf = m.cast(b, Cast::Bitcast, y, f32t);

        let ic = m.cmp(b, pred::IULT, x, y);
        let nic = m.bin(b, Bin::Xor, ic, t);
        let mir_ic = m.cmp(b, pred::IULE, y, x);
        let fc = m.cmp(b, pred::OLT, xf, yf);
        let nfc = m.bin(b, Bin::Xor, fc, t);
        let mir_fc = m.cmp(b, pred::ULE, yf, xf);
        let ueq = m.cmp(b, pred::UEQ, xf, yf);
        let nueq = m.bin(b, Bin::Xor, ueq, t);
        let nan_eq = m.cmp(b, pred::OEQ, xf, xf);
        let nan_une = m.cmp(b, pred::UNE, xf, xf);

        let i1t = m.int(1);
        let opaque_b = m.cast(b, Cast::Trunc, x, i1t);
        let not_opaque = m.bin(b, Bin::Xor, opaque_b, t);
        let sel_flip = m.select(b, not_opaque, x, y);
        let c2 = m.cmp(b, pred::EQ, x, k10);
        let b2 = m.cmp(b, pred::EQ, y, k20);
        let sel_or = m.select(b, c2, t, b2);
        let sel_and = m.select(b, c2, b2, f);
        let sel_not = m.select(b, c2, f, t);
        let sel_k = m.select(b, c2, k10, k20);
        let eq_10 = m.cmp(b, pred::EQ, sel_k, k10);
        let eq_20 = m.cmp(b, pred::EQ, sel_k, k20);
        let eq_30 = m.cmp(b, pred::EQ, sel_k, k30);
        let z = m.cast(b, Cast::ZExt, c2, i32t);
        let z_eq0 = m.cmp(b, pred::EQ, z, k0);
        let z_eq1 = m.cmp(b, pred::EQ, z, k1);
        let z_ne1 = m.cmp(b, pred::NE, k1, z);
        let z_and1 = m.bin(b, Bin::And, z, k1);
        let z_and2 = m.bin(b, Bin::And, z, k2);

        let w = |m: &mut Module, v: V| m.cast(b, Cast::ZExt, v, i32t);
        let vals = [
            (w(&mut m, nic), w(&mut m, mir_ic)),
            (w(&mut m, nfc), w(&mut m, mir_fc)),
            (w(&mut m, nueq), w(&mut m, nan_eq)),
            (w(&mut m, nan_une), sel_flip),
            (w(&mut m, sel_or), w(&mut m, sel_and)),
            (w(&mut m, sel_not), w(&mut m, eq_10)),
            (w(&mut m, eq_20), w(&mut m, eq_30)),
            (w(&mut m, z_eq0), w(&mut m, z_eq1)),
            (w(&mut m, z_ne1), z_and1),
            (z_and2, k0),
        ];
        for (p, q) in vals {
            m.call(b, writes, vec![p, q]);
        }
        m.terminate(b, Term::Ret);
        m.optimise_extra(FOLD | REUSE | DEAD, EXTRA_EXT_FOLD);

        let st = stores(&m, b);
        assert_eq!(st[0][0], st[0][1], "icmp IUGE(x,y) merges with IULE(y,x)");
        assert_eq!(st[1][0], st[1][1], "fcmp UGE(xf,yf) merges with ULE(yf,xf)");
        for &id in &m.blocks[b].body {
            if let Op::Cmp(p, _, _) = m.insts[id as usize].op {
                assert_ne!(p, pred::ONE, "must never emit fcmp ONE (AMD driver bug)");
            }
        }
        assert!(matches!(st[2][1], V::Inst(_)), "fcmp OEQ(xf, xf) must stay");
        assert!(matches!(st[3][0], V::Inst(_)), "fcmp UNE(xf, xf) must stay");
        let V::Inst(sf) = st[3][1] else { panic!() };
        assert!(
            matches!(m.insts[sf as usize].op, Op::Select(c, a, z) if (c, a, z) == (opaque_b, y, x))
        );
        let unwrap_zext = |v: V| match v {
            V::Inst(id) => match m.insts[id as usize].op {
                Op::Cast(Cast::ZExt, inner) => inner,
                _ => panic!("expected zext, got {:?}", m.insts[id as usize].op),
            },
            _ => panic!("expected inst, got {v:?}"),
        };
        let V::Inst(or_id) = unwrap_zext(st[4][0]) else { panic!() };
        assert!(matches!(m.insts[or_id as usize].op, Op::Bin(Bin::Or, a, b) if (a, b) == (c2, b2)));
        let V::Inst(and_id) = unwrap_zext(st[4][1]) else { panic!() };
        assert!(matches!(m.insts[and_id as usize].op, Op::Bin(Bin::And, a, b) if (a, b) == (c2, b2)));
        let V::Inst(not_id) = unwrap_zext(st[5][0]) else { panic!() };
        assert!(matches!(m.insts[not_id as usize].op, Op::Cmp(pred::NE, a, k) if (a, k) == (x, k10)));
        assert_eq!(unwrap_zext(st[5][1]), c2, "eq(select(c2,10,20),10) => c2");
        assert_eq!(unwrap_zext(st[6][0]), V::Inst(not_id), "eq(select(c2,10,20),20) => !c2");
        assert_eq!(st[6][1], k0, "eq(select(c2,10,20),30) => false");
        assert_eq!(unwrap_zext(st[7][0]), V::Inst(not_id), "eq(zext c2, 0) => !c2");
        assert_eq!(unwrap_zext(st[7][1]), c2, "eq(zext c2, 1) => c2");
        assert_eq!(unwrap_zext(st[8][0]), V::Inst(not_id), "ne(1, zext c2) => !c2");
        assert_eq!(st[8][1], z, "and(zext c2, 1) => zext c2");
        assert_eq!(st[9][0], k0, "and(zext c2, 2) => 0");
        m.write();
    }

    #[test]
    fn fcmp_opposite_matches_ieee754_for_all_predicates_including_nans() {
        let samples = [
            0.0f32.to_bits(),
            (-0.0f32).to_bits(),
            1.0f32.to_bits(),
            (-2.5f32).to_bits(),
            f32::INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
            f32::NAN.to_bits(),
            0x7F80_0001u32,
        ];
        for p in 0..=15u8 {
            let build = || {
                let mut k = kit();
                let (i32t, f32t) = (k.m.int(32), k.m.float());
                let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
                let inp = k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
                let (k0, k1) = (k.m.i32(0), k.m.i32(1));
                let a = k.m.call(k.b, inp, vec![k0, k0]);
                let b = k.m.call(k.b, inp, vec![k1, k0]);
                let af = k.m.cast(k.b, Cast::Bitcast, a, f32t);
                let bf = k.m.cast(k.b, Cast::Bitcast, b, f32t);
                let c = k.m.cmp(k.b, p, af, bf);
                let yes = k.m.bool(true);
                let nc = k.m.bin(k.b, Bin::Xor, c, yes);
                let z = k.m.cast(k.b, Cast::ZExt, nc, i32t);
                k.m.call(k.b, k.writes, vec![k0, z]);
                k.m.terminate(k.b, Term::Ret);
                k.m
            };
            let plain = build();
            let mut opt = build();
            opt.optimise_extra(FOLD | REUSE | DEAD, EXTRA_EXT_FOLD);
            for &x in &samples {
                for &y in &samples {
                    assert_eq!(
                        run(&opt, &[x, y]),
                        run(&plain, &[x, y]),
                        "pred {p}, x={x:#x}, y={y:#x}"
                    );
                }
            }
        }
    }

    #[test]
    fn canonical_facts_propagate_flipped_comparisons() {
        let Diamond {
            k: Kit { mut m, writes, .. },
            x,
            y,
            then,
            other,
            ..
        } = diamond();
        let flipped_true = m.cmp(then, pred::IUGT, y, x);
        let flipped_false = m.cmp(then, pred::IULE, y, x);
        let s1 = m.select(then, flipped_true, x, y);
        let s2 = m.select(then, flipped_false, x, y);
        m.call(then, writes, vec![s1, s2]);
        let o1 = m.cmp(other, pred::IULE, y, x);
        let o2 = m.cmp(other, pred::IUGT, y, x);
        let s3 = m.select(other, o1, x, y);
        let s4 = m.select(other, o2, x, y);
        m.call(other, writes, vec![s3, s4]);
        m.optimise_extra(FOLD | FACTS | DEAD, EXTRA_EXT_FOLD);
        assert_eq!(stores(&m, then), [[x, y]]);
        assert_eq!(stores(&m, other), [[x, y]]);
        m.write();
    }

    #[test]
    fn local_and_shared_memory_forwarding_non_aliasing_and_dse() {
        let mut k = kit();
        let (i32t, void) = (k.m.int(32), k.m.void());
        let arr = k.m.array(4, i32t);
        let priv_a = k.m.global("priv_a", arr, 0);
        let priv_b = k.m.global("priv_b", arr, 0);
        let lds = k.m.global("lds", arr, 3);
        let bty = k.m.func_ty(void, vec![i32t, i32t]);
        k.m.ptr(bty);
        let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
        let (k0, k1, k2, k9, k80) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(9), k.m.i32(80));
        let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
        let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
        let dyn_idx = k.m.call(k.b, k.reads, vec![k2, k2]);

        let pa0 = k.m.element(k.b, priv_a, k0);
        let pa1 = k.m.element(k.b, priv_a, k1);
        let pb0 = k.m.element(k.b, priv_b, k0);
        let lds0 = k.m.element(k.b, lds, k0);
        let lds1 = k.m.element(k.b, lds, k1);
        k.m.store(k.b, pa0, v1);
        k.m.store(k.b, pa1, v2);
        k.m.store(k.b, pa0, v2);
        k.m.store(k.b, pb0, v1);
        k.m.store(k.b, lds0, v1);
        k.m.call(k.b, k.writes, vec![v1, v2]);
        let lds_read1 = k.m.load(k.b, lds0);
        k.m.call(k.b, k.writes, vec![v2, v1]);
        let lds_read2 = k.m.load(k.b, lds0);
        k.m.call(k.b, barrier, vec![k80, k9]);
        let pa0_after_bar = k.m.load(k.b, pa0);
        let lds0_after_bar = k.m.load(k.b, lds0);
        let pa_dyn = k.m.element(k.b, priv_a, dyn_idx);
        k.m.store(k.b, pa_dyn, v1);
        let pa0_after_dyn = k.m.load(k.b, pa0);
        let pb0_after_dyn = k.m.load(k.b, pb0);
        k.m.store(k.b, lds0, v1);
        let lds1_read = k.m.load(k.b, lds1);
        k.m.store(k.b, lds0, v2);
        let lds_dyn = k.m.element(k.b, lds, dyn_idx);
        k.m.store(k.b, lds1, v1);
        let lds_dyn_read = k.m.load(k.b, lds_dyn);
        k.m.store(k.b, lds1, v2);

        k.m.call(k.b, k.writes, vec![lds_read1, lds_read2]);
        k.m.call(k.b, k.writes, vec![pa0_after_bar, lds0_after_bar]);
        k.m.call(k.b, k.writes, vec![pa0_after_dyn, pb0_after_dyn]);
        k.m.call(k.b, k.writes, vec![lds1_read, lds_dyn_read]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise_extra(DEAD, EXTRA_MEM_FWD);

        let st = stores(&k.m, k.b);
        assert_eq!(
            st[2],
            [lds_read1, lds_read1],
            "lds0 store MUST NOT forward to load, while load-to-load reuse survives UAV store"
        );
        assert_eq!(st[3][0], v2, "pa0 forwarded across barrier");
        assert_eq!(st[3][1], lds0_after_bar, "lds0 NOT reused across barrier");
        assert_eq!(st[4][0], pa0_after_dyn, "pa0 NOT forwarded across dynamic store to priv_a");
        assert_eq!(st[4][1], v1, "pb0 forwarded across dynamic store to priv_a");

        let count_stores_to = |ptr: V| -> usize {
            k.m.blocks[k.b]
                .body
                .iter()
                .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Store(p, _) if p == ptr))
                .count()
        };
        assert_eq!(count_stores_to(pa0), 1, "first dead store to pa0 eliminated");
        assert_eq!(count_stores_to(lds0), 2, "pre-barrier lds0 kept; dead post-barrier lds0 dropped");
        assert_eq!(count_stores_to(lds1), 2, "intervening dynamic lds load preserves both lds1 stores");
        k.m.write();
    }

    #[test]
    fn shared_store_to_load_not_forwarded_wave_leader_election() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let arr = k.m.array(8, i32t);
        let lds = k.m.global("lds", arr, 3);
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let lane = k.m.call(k.b, k.reads, vec![k0, k0]);
        let bucket = k.m.call(k.b, k.reads, vec![k1, k1]);
        let v2 = k.m.call(k.b, k.reads, vec![k2, k2]);

        let lds_dyn = k.m.element(k.b, lds, bucket);
        k.m.store(k.b, lds_dyn, lane);
        let win_dyn = k.m.load(k.b, lds_dyn);
        let win_dyn_2 = k.m.load(k.b, lds_dyn);
        k.m.store(k.b, lds_dyn, v2);
        let after_dyn = k.m.load(k.b, lds_dyn);

        let lds0 = k.m.element(k.b, lds, k0);
        let lds1 = k.m.element(k.b, lds, k1);
        k.m.store(k.b, lds0, lane);
        let win_c = k.m.load(k.b, lds0);
        k.m.store(k.b, lds1, v2);
        let win_c_2 = k.m.load(k.b, lds0);
        k.m.store(k.b, lds0, v2);
        let after_c = k.m.load(k.b, lds0);

        k.m.call(k.b, k.writes, vec![win_dyn, win_dyn_2]);
        k.m.call(k.b, k.writes, vec![after_dyn, win_c]);
        k.m.call(k.b, k.writes, vec![win_c_2, after_c]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise_extra(DEAD, EXTRA_MEM_FWD);

        let st = stores(&k.m, k.b);
        assert_eq!(st[0], [win_dyn, win_dyn], "dynamic LDS store not forwarded; load reused");
        assert_eq!(st[1][0], after_dyn, "dynamic LDS overwrite invalidates cached load and does not forward");
        assert_eq!(st[1][1], win_c, "const LDS store not forwarded");
        assert_eq!(st[2][0], win_c, "const LDS load reused across unrelated const LDS store");
        assert_eq!(st[2][1], after_c, "const LDS overwrite invalidates cached load and does not forward");

        let count_stores_to = |ptr: V| -> usize {
            k.m.blocks[k.b]
                .body
                .iter()
                .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Store(p, _) if p == ptr))
                .count()
        };
        assert_eq!(count_stores_to(lds_dyn), 2, "observed dynamic LDS store must not be dropped");
        assert_eq!(count_stores_to(lds0), 2, "observed const LDS store must not be dropped");
        k.m.write();
    }

    #[test]
    fn escaped_private_global_and_loop_header_do_not_misforward() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let arr = k.m.array(2, i32t);
        let p = k.m.global("esc", arr, 0);
        let ptr_ty = k.m.ptr(i32t);
        let cty = k.m.func_ty(i32t, vec![ptr_ty]);
        k.m.ptr(cty);
        let escape_fn = k.m.function("dx.op.unknownMutate", cty, Some(Attr::NoUnwind), false);
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let p0 = k.m.element(k.b, p, k0);
        k.m.store(k.b, p0, k1);
        k.m.call(k.b, escape_fn, vec![p0]);
        let after = k.m.load(k.b, p0);
        k.m.call(k.b, k.writes, vec![after, k2]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise_extra(DEAD, EXTRA_MEM_FWD);
        assert_eq!(stores(&k.m, k.b), [[after, k2]], "escaped global must reload after call");
        k.m.write();

        let mut k = kit();
        let i32t = k.m.int(32);
        let arr = k.m.array(2, i32t);
        let priv_g = k.m.global("loop_priv", arr, 0);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let p0 = k.m.element(k.b, priv_g, k0);
        k.m.store(k.b, p0, k0);
        let (head, exit) = (k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(head));
        let idx = k.m.phi(head, i32t);
        let cur = k.m.load(head, p0);
        let inc = k.m.bin(head, Bin::Add, cur, k1);
        k.m.store(head, p0, inc);
        let next = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next, k4);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, k.b), (next, head)]);
        let final_v = k.m.load(exit, p0);
        k.m.call(exit, k.writes, vec![final_v, k0]);
        k.m.terminate(exit, Term::Ret);
        k.m.optimise_extra(ALL, EXTRA_ALL);
        assert!(
            k.m.blocks[head]
                .body
                .iter()
                .any(|&id| matches!(k.m.insts[id as usize].op, Op::Load(_))),
            "load inside loop header must NOT be forwarded from preheader"
        );
        k.m.write();
    }

    #[test]
    fn ptr_path_aliasing_scalar_aggregate_signed_multidim_and_deep_gep() {
        {
            let mut k = kit();
            let i32t = k.m.int(32);
            let ptr_i32 = k.m.ptr(i32t);
            let g = k.m.global("scalar_g", i32t, 0);
            let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
            let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
            let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
            let g_gep0 = k.m.push(k.b, ptr_i32, Op::Gep(i32t, g, vec![k0]));
            k.m.store(k.b, g, v1);
            let read_via_gep = k.m.load(k.b, g_gep0);
            k.m.store(k.b, g_gep0, v2);
            let read_via_global = k.m.load(k.b, g);
            k.m.call(k.b, k.writes, vec![read_via_gep, read_via_global]);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise_extra(DEAD, EXTRA_MEM_FWD);
            assert_eq!(
                stores(&k.m, k.b),
                [[v1, v2]],
                "scalar V::Global(g) and gep(i32, g, 0) must share canonical slot"
            );
            let mut k2m = kit();
            let i32t = k2m.m.int(32);
            let ptr_lds = k2m.m.ptr_in(i32t, 3);
            let sg = k2m.m.global("scalar_lds", i32t, 3);
            let (z0, z1) = (k2m.m.i32(0), k2m.m.i32(1));
            let a = k2m.m.call(k2m.b, k2m.reads, vec![z0, z0]);
            let b = k2m.m.call(k2m.b, k2m.reads, vec![z1, z1]);
            let sg_gep0 = k2m.m.push(k2m.b, ptr_lds, Op::Gep(i32t, sg, vec![z0]));
            k2m.m.store(k2m.b, sg, a);
            k2m.m.store(k2m.b, sg_gep0, b);
            let out = k2m.m.load(k2m.b, sg);
            let out2 = k2m.m.load(k2m.b, sg_gep0);
            k2m.m.call(k2m.b, k2m.writes, vec![out, out2]);
            k2m.m.terminate(k2m.b, Term::Ret);
            k2m.m.optimise_extra(DEAD, EXTRA_MEM_FWD);
            assert_eq!(
                stores(&k2m.m, k2m.b),
                [[out, out]],
                "LDS scalar alias must NOT forward store b, but MUST reuse load out"
            );
            let rem_stores = k2m.m.blocks[k2m.b]
                .body
                .iter()
                .filter(|&&id| matches!(k2m.m.insts[id as usize].op, Op::Store(..)))
                .count();
            assert_eq!(rem_stores, 1, "overwritten store via equivalent scalar GEP drops first");
            let _ = k2;
        }

        {
            let mut k = kit();
            let i32t = k.m.int(32);
            let st_ty = k.m.named_struct("pair", vec![i32t, i32t]);
            let ptr_i32 = k.m.ptr(i32t);
            let g = k.m.global("agg_g", st_ty, 0);
            let (k0, k1) = (k.m.i32(0), k.m.i32(1));
            let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
            let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
            let agg_k = k.m.aggregate(st_ty, &[k1, k1]);
            let f0 = k.m.push(k.b, ptr_i32, Op::Gep(st_ty, g, vec![k0, k0]));
            k.m.store(k.b, f0, v1);
            let whole = k.m.load(k.b, g);
            let whole_f0 = k.m.extract(k.b, whole, 0);
            k.m.store(k.b, f0, v2);
            k.m.store(k.b, g, agg_k);
            let f0_after_agg = k.m.load(k.b, f0);
            k.m.call(k.b, k.writes, vec![whole_f0, f0_after_agg]);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise_extra(DEAD, EXTRA_MEM_FWD);
            assert_eq!(
                stores(&k.m, k.b),
                [[whole_f0, f0_after_agg]],
                "whole-aggregate store must invalidate field load (no stale v2)"
            );
            let f0_stores = k.m.blocks[k.b]
                .body
                .iter()
                .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Store(p, _) if p == f0))
                .count();
            assert_eq!(f0_stores, 2, "whole-aggregate load must preserve preceding field store");
        }

        {
            let mut k = kit();
            let i32t = k.m.int(32);
            let ptr_i32 = k.m.ptr(i32t);
            let arr = k.m.array(4, i32t);
            let g = k.m.global("signed_g", arr, 0);
            let (k0, k1, km1) = (k.m.i32(0), k.m.i32(1), k.m.i32(u32::MAX));
            let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
            let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
            let p0 = k.m.element(k.b, g, k0);
            let p1 = k.m.element(k.b, g, k1);
            let p1_m1 = k.m.push(k.b, ptr_i32, Op::Gep(i32t, p1, vec![km1]));
            let p0_m1 = k.m.push(k.b, ptr_i32, Op::Gep(i32t, p0, vec![km1]));

            k.m.store(k.b, p0, v1);
            k.m.store(k.b, p1_m1, v2);
            let after_inbounds = k.m.load(k.b, p0);

            k.m.store(k.b, p0, v1);
            let oob_rd = k.m.load(k.b, p0_m1);
            k.m.store(k.b, p0, v2);
            k.m.store(k.b, p0_m1, v1);
            let after_oob_st = k.m.load(k.b, p0);

            k.m.call(k.b, k.writes, vec![after_inbounds, oob_rd]);
            k.m.call(k.b, k.writes, vec![after_oob_st, k0]);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise_extra(DEAD, EXTRA_MEM_FWD);
            let st = stores(&k.m, k.b);
            assert_eq!(st[0][0], v2, "gep(p1, -1) must alias p0 and forward v2");
            assert_eq!(st[1][0], after_oob_st, "OOB negative GEP store must invalidate p0");
            let p0_stores = k.m.blocks[k.b]
                .body
                .iter()
                .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Store(p, _) if p == p0))
                .count();
            assert_eq!(p0_stores, 2, "OOB negative GEP load must preserve earlier p0 store");
        }

        {
            let mut k = kit();
            let i32t = k.m.int(32);
            let ptr_i32 = k.m.ptr(i32t);
            let inner = k.m.array(2, i32t);
            let outer = k.m.array(2, inner);
            let g = k.m.global("md_g", outer, 0);
            let (k0, k1) = (k.m.i32(0), k.m.i32(1));
            let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
            let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
            let p10 = k.m.push(k.b, ptr_i32, Op::Gep(outer, g, vec![k0, k1, k0]));
            let p01 = k.m.push(k.b, ptr_i32, Op::Gep(outer, g, vec![k0, k0, k1]));
            let p01_flat = k.m.push(k.b, ptr_i32, Op::Gep(i32t, p01, vec![k1]));

            k.m.store(k.b, p10, v1);
            let rd_flat = k.m.load(k.b, p01_flat);
            k.m.store(k.b, p10, v2);
            k.m.store(k.b, p01_flat, v1);
            let rd_p10 = k.m.load(k.b, p10);

            k.m.call(k.b, k.writes, vec![rd_flat, rd_p10]);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise_extra(DEAD, EXTRA_MEM_FWD);
            assert_eq!(
                stores(&k.m, k.b),
                [[rd_flat, rd_p10]],
                "flattened multi-dim GEP store must invalidate [1, 0]"
            );
            let p10_stores = k.m.blocks[k.b]
                .body
                .iter()
                .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Store(p, _) if p == p10))
                .count();
            assert_eq!(
                p10_stores, 2,
                "flattened multi-dim GEP load must prevent DSE of [1, 0] store"
            );
        }

        {
            let mut k = kit();
            let i32t = k.m.int(32);
            let ptr_i32 = k.m.ptr(i32t);
            let arr = k.m.array(4, i32t);
            let g = k.m.global("deep_g", arr, 0);
            let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
            let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
            let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
            let dyn_idx = k.m.call(k.b, k.reads, vec![k2, k2]);
            let p0 = k.m.element(k.b, g, k0);
            let mut p_deep_const = p0;
            let mut p_deep_dyn = k.m.element(k.b, g, dyn_idx);
            for _ in 0..35 {
                p_deep_const = k.m.push(k.b, ptr_i32, Op::Gep(i32t, p_deep_const, vec![k0]));
                p_deep_dyn = k.m.push(k.b, ptr_i32, Op::Gep(i32t, p_deep_dyn, vec![k0]));
            }

            k.m.store(k.b, p0, v1);
            k.m.store(k.b, p_deep_const, v2);
            let after_deep_const = k.m.load(k.b, p0);

            k.m.store(k.b, p0, v1);
            let deep_rd = k.m.load(k.b, p_deep_dyn);
            k.m.store(k.b, p0, v2);
            k.m.store(k.b, p_deep_dyn, v1);
            let after_deep_st = k.m.load(k.b, p0);
            k.m.store(k.b, p0, v2);
            let deep_rmw = k.m.atomic(k.b, crate::emit::bitcode::Rmw::Add, p_deep_dyn, k1);
            let after_deep_rmw = k.m.load(k.b, p0);

            k.m.call(k.b, k.writes, vec![after_deep_const, deep_rd]);
            k.m.call(k.b, k.writes, vec![after_deep_st, deep_rmw]);
            k.m.call(k.b, k.writes, vec![after_deep_rmw, k0]);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise_extra(DEAD, EXTRA_MEM_FWD);
            let st = stores(&k.m, k.b);
            assert_eq!(st[0][0], v2, "36-hop constant GEP must alias p0");
            assert_eq!(st[1][0], after_deep_st, "36-hop dynamic GEP store must invalidate p0");
            assert_eq!(st[2][0], after_deep_rmw, "36-hop dynamic GEP atomic must invalidate p0");
            let p0_stores = k.m.blocks[k.b]
                .body
                .iter()
                .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Store(p, _) if p == p0))
                .count();
            assert_eq!(
                p0_stores, 3,
                "36-hop dynamic load/store/atomic must preserve all 3 live p0 stores"
            );
        }
    }

    #[test]
    fn adjacent_redundant_barrier_elimination_and_negative_controls() {
        let mut k = kit();
        let (i32t, void) = (k.m.int(32), k.m.void());
        let bty = k.m.func_ty(void, vec![i32t, i32t]);
        k.m.ptr(bty);
        let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
        let arr = k.m.array(4, i32t);
        let lds = k.m.global("lds", arr, 3);
        let (k0, k1, k8, k9, k11, k80) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(8),
            k.m.i32(9),
            k.m.i32(11),
            k.m.i32(80),
        );
        let x = k.m.call(k.b, k.reads, vec![k0, k1]);
        k.m.call(k.b, barrier, vec![k80, k11]);
        let pure_sum = k.m.bin(k.b, Bin::Add, x, k1);
        k.m.call(k.b, barrier, vec![k80, k9]);
        let p0 = k.m.element(k.b, lds, k0);
        let lv = k.m.load(k.b, p0);
        k.m.call(k.b, barrier, vec![k80, k9]);
        k.m.call(k.b, barrier, vec![k80, k11]);
        k.m.call(k.b, barrier, vec![k80, k11]);
        k.m.store(k.b, p0, pure_sum);
        k.m.call(k.b, barrier, vec![k80, k8]);
        k.m.call(k.b, barrier, vec![k80, k1]);
        k.m.call(k.b, barrier, vec![k80, k9]);
        k.m.call(k.b, k.writes, vec![lv, pure_sum]);
        let next = k.m.new_block();
        k.m.terminate(k.b, Term::Br(next));
        k.m.call(next, barrier, vec![k80, k9]);
        k.m.terminate(next, Term::Ret);

        k.m.optimise_extra(0, EXTRA_BARRIERS);
        let barrier_modes = |b: usize| -> Vec<u64> {
            k.m.blocks[b]
                .body
                .iter()
                .filter_map(|&id| match &k.m.insts[id as usize].op {
                    Op::Call(f, args) if k.m.funcs[*f as usize].name == "dx.op.barrier" => {
                        k.m.int_k(args[1]).map(|(_, m)| m)
                    }
                    _ => None,
                })
                .collect()
        };
        assert_eq!(
            barrier_modes(k.b),
            vec![11, 9, 11, 8, 1, 9],
            "only strictly covered adjacent barriers should drop"
        );
        assert_eq!(barrier_modes(next), vec![9], "cross-block barrier must stay");
        k.m.write();
    }

    #[test]
    fn read_after_read_barrier_coalescing_and_soundness_negatives() {
        let trace_lds_ops = |m: &Module, b: usize| -> String {
            m.blocks[b]
                .body
                .iter()
                .filter_map(|&id| match &m.insts[id as usize].op {
                    Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.barrier" => Some('B'),
                    Op::Load(_) => Some('R'),
                    Op::Store(..) => Some('W'),
                    Op::AtomicRmw(..) | Op::CmpXchg(..) => Some('A'),
                    _ => None,
                })
                .collect()
        };

        for (base, extra) in [
            (0, EXTRA_BARRIERS),
            (ALL, EXTRA_BARRIERS),
            (ALL, EXTRA_ALL),
        ] {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(8, i32t);
            let lds = k.m.global("lds", arr, 3);
            let (k0, k1, k9, k80) = (k.m.i32(0), k.m.i32(1), k.m.i32(9), k.m.i32(80));
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);

            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p1);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p0);
            let next_v = k.m.bin(k.b, Bin::Add, r1, k1);
            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, next_v);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r3 = k.m.load(k.b, p1);
            k.m.call(k.b, k.writes, vec![r1, r2]);
            k.m.call(k.b, k.writes, vec![r3, k0]);
            k.m.terminate(k.b, Term::Ret);

            assert_eq!(trace_lds_ops(&k.m, k.b), "BWBRBRBWBR");
            k.m.optimise_extra(base, extra);
            assert_eq!(
                trace_lds_ops(&k.m, k.b),
                "BWBRRBWBR",
                "middle read-after-read barrier must drop while write barriers stay"
            );
            k.m.write();
        }

        {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(8, i32t);
            let lds = k.m.global("lds", arr, 3);
            let priv_g = k.m.global("priv_g", arr, 0);
            let (k0, k1, k2, k9, k80) = (
                k.m.i32(0),
                k.m.i32(1),
                k.m.i32(2),
                k.m.i32(9),
                k.m.i32(80),
            );
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);
            let p2 = k.m.element(k.b, lds, k2);
            let priv0 = k.m.element(k.b, priv_g, k0);
            k.m.store(k.b, priv0, v0);

            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p0);
            let alu = k.m.bin(k.b, Bin::Xor, r1, k2);
            let pure_c = k.m.call(k.b, k.pure, vec![alu, k1]);
            let priv_ld = k.m.load(k.b, priv0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p1);
            let alu2 = k.m.bin(k.b, Bin::Add, pure_c, priv_ld);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r3 = k.m.load(k.b, p2);
            let sum = k.m.bin(k.b, Bin::Add, r2, r3);
            let sum = k.m.bin(k.b, Bin::Add, sum, alu2);
            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, sum);
            k.m.terminate(k.b, Term::Ret);

            k.m.optimise_extra(0, EXTRA_BARRIERS);
            assert_eq!(trace_lds_ops(&k.m, k.b), "WBWBRRRRBW");
            k.m.write();
        }

        {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(4, i32t);
            let lds = k.m.global("lds", arr, 3);
            let (k0, k1, k9, k80) = (k.m.i32(0), k.m.i32(1), k.m.i32(9), k.m.i32(80));
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);

            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p1);
            k.m.call(k.b, k.writes, vec![r1, r2]);
            k.m.terminate(k.b, Term::Ret);

            assert_eq!(trace_lds_ops(&k.m, k.b), "BWBRBR");
            k.m.optimise_extra(0, EXTRA_BARRIERS);
            assert_eq!(trace_lds_ops(&k.m, k.b), "BWBRR");
            k.m.write();
        }

        {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(4, i32t);
            let lds = k.m.global("lds", arr, 3);
            let (k0, k1, k9, k80) = (k.m.i32(0), k.m.i32(1), k.m.i32(9), k.m.i32(80));
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);

            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p1);
            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, r1);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p1);
            k.m.call(k.b, k.writes, vec![r1, r2]);
            k.m.terminate(k.b, Term::Ret);

            k.m.optimise_extra(ALL, EXTRA_ALL);
            assert_eq!(trace_lds_ops(&k.m, k.b), "BWBRBWBR");
            k.m.write();
        }

        for kind in 0..6 {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let fty_i32 = k.m.func_ty(i32t, vec![i32t, i32t]);
            k.m.ptr(fty_i32);
            let uav_atomic =
                k.m.function("dx.op.atomicBinOp.i32", fty_i32, Some(Attr::NoUnwind), false);
            let wave_op = k.m.function(
                "dx.op.waveReadLaneFirst.i32",
                fty_i32,
                Some(Attr::NoUnwind),
                false,
            );
            let arr = k.m.array(4, i32t);
            let lds = k.m.global("lds", arr, 3);
            let (k0, k1, k2, k9, k80) = (
                k.m.i32(0),
                k.m.i32(1),
                k.m.i32(2),
                k.m.i32(9),
                k.m.i32(80),
            );
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);
            let p2 = k.m.element(k.b, lds, k2);

            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p1);
            let side = match kind {
                0 => k.m.atomic(k.b, crate::emit::bitcode::Rmw::Add, p2, k1),
                1 => k.m.cmpxchg(k.b, p2, k0, k1),
                2 => k.m.call(k.b, uav_atomic, vec![r1, k1]),
                3 => k.m.call(k.b, k.reads, vec![r1, k2]),
                4 => {
                    k.m.call(k.b, k.writes, vec![r1, k2]);
                    r1
                }
                _ => k.m.call(k.b, wave_op, vec![r1, k0]),
            };
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.store(k.b, p0, side);
            k.m.call(k.b, k.writes, vec![r1, r2]);
            k.m.terminate(k.b, Term::Ret);

            let count_barriers = |m: &Module| -> usize {
                m.blocks[k.b]
                    .body
                    .iter()
                    .filter(|&&id| {
                        matches!(
                            &m.insts[id as usize].op,
                            Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.barrier"
                        )
                    })
                    .count()
            };
            assert_eq!(count_barriers(&k.m), 4);
            k.m.optimise_extra(ALL, EXTRA_ALL);
            assert_eq!(
                count_barriers(&k.m),
                4,
                "intervening side-effect/lane op kind={kind} must preserve all 4 barriers"
            );
            k.m.write();
        }

        {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(4, i32t);
            let lds = k.m.global("lds", arr, 3);
            let (k0, k1, k8, k9, k80) = (
                k.m.i32(0),
                k.m.i32(1),
                k.m.i32(8),
                k.m.i32(9),
                k.m.i32(80),
            );
            let v0 = k.m.call(k.b, k.reads, vec![k0, k1]);
            let cond = k.m.cmp(k.b, pred::EQ, v0, k1);
            let p0 = k.m.element(k.b, lds, k0);
            let p1 = k.m.element(k.b, lds, k1);

            k.m.call(k.b, barrier, vec![k80, k8]);
            let f1 = k.m.load(k.b, p0);
            k.m.call(k.b, barrier, vec![k80, k8]);
            let f2 = k.m.load(k.b, p1);
            k.m.call(k.b, barrier, vec![k80, k8]);

            k.m.store(k.b, p0, v0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r1 = k.m.load(k.b, p0);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let r2 = k.m.load(k.b, p1);
            let (then_blk, exit_blk) = (k.m.new_block(), k.m.new_block());
            k.m.terminate(k.b, Term::CondBr(cond, then_blk, exit_blk));

            let sum = k.m.bin(then_blk, Bin::Add, r1, r2);
            k.m.store(then_blk, p0, sum);
            k.m.terminate(then_blk, Term::Br(exit_blk));

            let out_f = k.m.bin(exit_blk, Bin::Add, f1, f2);
            k.m.call(exit_blk, k.writes, vec![out_f, r2]);
            k.m.terminate(exit_blk, Term::Ret);

            k.m.optimise_extra(ALL, EXTRA_ALL);
            assert_eq!(
                trace_lds_ops(&k.m, k.b),
                "BRBRBWBRBR",
                "fence-only barriers and branch-exiting WAR barrier must stay intact"
            );
            k.m.write();
        }
    }

    #[test]
    fn extra_opt_unset_leaves_all_extra_passes_off_and_byte_identical() {
        let build = || {
            let mut k = kit();
            let (i32t, f32t, void) = (k.m.int(32), k.m.float(), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(4, i32t);
            let priv_g = k.m.global("p_g", arr, 0);
            let lds = k.m.global("s_g", arr, 3);
            let (k0, k1, k8, k9, k80) = (k.m.i32(0), k.m.i32(1), k.m.i32(8), k.m.i32(9), k.m.i32(80));
            let x = k.m.call(k.b, k.reads, vec![k0, k1]);
            let mul8 = k.m.bin(k.b, Bin::Mul, x, k8);
            let xf = k.m.cast(k.b, Cast::SiToFp, mul8, f32t);
            let yf = k.m.f32(2.5f32.to_bits());
            let fadd = k.m.bin(k.b, Bin::Add, xf, yf);
            let fi = k.m.cast(k.b, Cast::FpToSi, fadd, i32t);
            let p0 = k.m.element(k.b, priv_g, k0);
            k.m.store(k.b, p0, fi);
            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let p0_after = k.m.load(k.b, p0);
            let lds0 = k.m.element(k.b, lds, k0);
            k.m.store(k.b, lds0, p0_after);
            k.m.call(k.b, k.writes, vec![p0_after, k1]);
            k.m.terminate(k.b, Term::Ret);
            (k.m, k.b, mul8, p0_after)
        };
        let inst_id = |v: V| match v {
            V::Inst(id) => id,
            other => panic!("expected V::Inst, got {other:?}"),
        };
        let count_barriers = |m: &Module, b: usize| {
            m.blocks[b]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(
                        &m.insts[id as usize].op,
                        Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.barrier"
                    )
                })
                .count()
        };

        let (mut m_base, b0, mul8_0, p0_ld_0) = build();
        m_base.optimise(ALL);
        let bytes_base = crate::emit::with_shader_opt_extra(0, || m_base.write());

        let (mut m_zero, b1, mul8_1, p0_ld_1) = build();
        m_zero.optimise_extra(ALL, 0);
        let bytes_zero = crate::emit::with_shader_opt_extra(0, || m_zero.write());
        assert_eq!(bytes_zero, bytes_base, "extra=0 must be byte-identical to baseline");
        assert!(matches!(m_zero.insts[inst_id(mul8_1) as usize].op, Op::Bin(Bin::Mul, ..)));
        assert!(m_zero.blocks[b1].body.contains(&inst_id(p0_ld_1)));
        assert_eq!(count_barriers(&m_zero, b1), 2);
        let _ = (b0, mul8_0, p0_ld_0);

        let (mut m_ext, b2, mul8_2, p0_ld_2) = build();
        m_ext.optimise_extra(ALL, EXTRA_ALL);
        let bytes_ext = crate::emit::with_shader_opt_extra(EXTRA_ALL, || m_ext.write());
        assert_ne!(bytes_ext, bytes_base, "EXTRA_ALL must emit optimized bitcode");
        assert!(matches!(m_ext.insts[inst_id(mul8_2) as usize].op, Op::Bin(Bin::Shl, ..)));
        assert!(!m_ext.blocks[b2].body.contains(&inst_id(p0_ld_2)));
        assert_eq!(count_barriers(&m_ext, b2), 1);

        let (mut m_fast_only, _, _, _) = build();
        m_fast_only.optimise_extra(ALL, EXTRA_FAST);
        let bytes_fast_only = crate::emit::with_shader_opt_extra(EXTRA_FAST, || m_fast_only.write());
        assert_ne!(bytes_fast_only, bytes_base, "EXTRA_FAST must alter f32 binary op records");
    }

    #[test]
    fn new_top_shader_opts_preserve_what_random_programs_store() {
        for seed in 1..=400u64 {
            let plain = random_program(seed);
            let inputs: Vec<Vec<u32>> = (0..6u32)
                .map(|n| {
                    (0..7u32)
                        .map(|i| match n {
                            0 => 0,
                            1 => i,
                            2 => u32::MAX - i,
                            _ => {
                                (seed as u32 ^ n)
                                    .wrapping_mul(0x9E37_79B9)
                                    .rotate_left(i * 5)
                                    ^ (i << 28)
                            }
                        })
                        .collect()
                })
                .collect();
            let expected: Vec<_> = inputs.iter().map(|i| run(&plain, i)).collect();
            for flags in [
                OptFlags {
                    exact_lower: true,
                    ..OptFlags::default()
                },
                OptFlags {
                    dead_lds_barriers: true,
                    ..OptFlags::default()
                },
                OptFlags {
                    readonly_loads: true,
                    ..OptFlags::default()
                },
                OptFlags {
                    host_tables: true,
                    licm: true,
                    narrow64_bits: true,
                    exact_lower: true,
                    dead_lds_barriers: true,
                    readonly_loads: true,
                },
            ] {
                for wave in [Some(32), Some(64)] {
                    let mut m = random_program(seed);
                    m.optimise_with_flags(
                        ALL,
                        EXTRA_ALL,
                        flags,
                        OptCtx {
                            wave_size: wave,
                            threads: Some([64, 1, 1]),
                            writes_guest_memory: true,
                        },
                    );
                    for (i, want) in inputs.iter().zip(&expected) {
                        assert_eq!(
                            &run(&m, i),
                            want,
                            "seed {seed}, wave {wave:?}, flags {flags:?}"
                        );
                    }
                    m.write();
                }
            }
        }
    }

    #[test]
    fn exact_lower_simplifies_shifts_mbcnt_wave32_ballot_and_empty_blocks() {
        let build = |flags: OptFlags, wave_size: u32| -> (usize, usize, bool) {
            let mut k = kit();
            let (i32t, i1t, void) = (k.m.int(32), k.m.int(1), k.m.void());
            let v4 = k.m.named_struct("dx.types.v4i32", vec![i32t, i32t, i32t, i32t]);
            let ty_1 = k.m.func_ty(i32t, vec![i32t]);
            let ty_ballot = k.m.func_ty(v4, vec![i32t, i1t]);
            let ty_2 = k.m.func_ty(i32t, vec![i32t, i32t]);
            let ty_3 = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let ty_sink = k.m.func_ty(void, vec![i32t, i32t]);
            let f_lane = k
                .m
                .function("dx.op.threadIdInGroup.i32", ty_1, Some(Attr::ReadNone), false);
            let f_ballot = k.m.function(
                "dx.op.waveActiveBallot",
                ty_ballot,
                Some(Attr::NoUnwind),
                false,
            );
            let f_ff = k
                .m
                .function("dx.op.unaryBits.i32", ty_2, Some(Attr::ReadNone), false);
            let f_read = k.m.function(
                "dx.op.waveReadLaneAt.i32",
                ty_3,
                Some(Attr::ReadOnly),
                false,
            );
            let f_sink = k
                .m
                .function("dx.op.rawBufferStore.i32", ty_sink, Some(Attr::NoUnwind), false);
            let (k0, k24, k32, k95, k116, k117) = (
                k.m.i32(0),
                k.m.i32(24),
                k.m.i32(32),
                k.m.i32(95),
                k.m.i32(116),
                k.m.i32(117),
            );
            let k_true = k.m.bool(true);
            let x = k.m.call(k.b, k.reads, vec![k0, k0]);
            let shl = k.m.bin(k.b, Bin::Shl, x, k24);
            let ashr = k.m.bin(k.b, Bin::AShr, shl, k24);
            let lane = k.m.call(k.b, f_lane, vec![k95]);
            let cmp = k.m.cmp(k.b, pred::IULT, lane, k32);
            let lo = k.m.select(k.b, cmp, lane, k32);
            let sub = k.m.bin(k.b, Bin::Sub, lane, k32);
            let hi = k.m.select(k.b, cmp, k0, sub);
            let lane_sum = k.m.bin(k.b, Bin::Add, lo, hi);
            let bal = k.m.call(k.b, f_ballot, vec![k116, k_true]);
            let bal0 = k.m.extract(k.b, bal, 0);
            let first = k.m.call(k.b, f_ff, vec![k32, bal0]);
            let uni = k.m.call(k.b, f_read, vec![k117, x, first]);
            let s1 = k.m.bin(k.b, Bin::Add, ashr, lane_sum);
            let s2 = k.m.bin(k.b, Bin::Add, s1, uni);

            // Chain through empty trampolines to test empty-block pruning.
            let mid1 = k.m.new_block();
            let mid2 = k.m.new_block();
            let exit = k.m.new_block();
            k.m.terminate(k.b, Term::Br(mid1));
            k.m.terminate(mid1, Term::Br(mid2));
            k.m.terminate(mid2, Term::Br(exit));
            k.m.call(exit, f_sink, vec![k0, s2]);
            k.m.terminate(exit, Term::Ret);

            k.m.optimise_with_flags(
                ALL,
                0,
                flags,
                OptCtx {
                    wave_size: Some(wave_size),
                    threads: Some([64, 1, 1]),
                    writes_guest_memory: true,
                },
            );
            let reached = k.m.reached();
            let has_ballot = reached.iter().enumerate().any(|(b, &r)| {
                r && k.m.blocks[b].body.iter().any(|&id| {
                    matches!(
                        &k.m.insts[id as usize].op,
                        Op::Call(f, _) if k.m.funcs[*f as usize].name == "dx.op.waveActiveBallot"
                    )
                })
            });
            let live_blks = reached.iter().filter(|&&r| r).count();
            let total_insts: usize = reached
                .iter()
                .enumerate()
                .filter(|(_, r)| **r)
                .map(|(b, _)| k.m.blocks[b].body.len())
                .sum();
            (live_blks, total_insts, has_ballot)
        };

        let (blks_off, insts_off, ballot_off) = build(OptFlags::default(), 32);
        let (blks_on, insts_on, ballot_on) = build(
            OptFlags {
                exact_lower: true,
                ..OptFlags::default()
            },
            32,
        );
        assert_eq!(blks_off, 4);
        assert_eq!(blks_on, 2, "two empty trampoline blocks must be bypassed");
        assert!(ballot_off);
        assert!(!ballot_on, "Wave32 ballot(true)->firstbitLo->waveReadLaneAt must fold");
        assert!(insts_on + 6 < insts_off);
    }

    #[test]
    fn dead_lds_stores_and_orphaned_barriers_respect_cross_lane_and_loop_war() {
        let count = |m: &Module| -> (usize, usize) {
            let mut stores = 0usize;
            let mut barriers = 0usize;
            for b in &m.blocks {
                for &id in &b.body {
                    match &m.insts[id as usize].op {
                        Op::Store(..) => stores += 1,
                        Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.barrier" => {
                            barriers += 1
                        }
                        _ => {}
                    }
                }
            }
            (stores, barriers)
        };

        let run_straight = |dead_on: bool| -> (usize, usize) {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            let tty = k.m.func_ty(i32t, vec![i32t]);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let f_tid = k.m.function("dx.op.threadIdInGroup.i32", tty, Some(Attr::ReadNone), false);
            let arr = k.m.array(64, i32t);
            let lds = k.m.global("lds", arr, 3);
            let (k0, k1, k9, k15, k16, k80, k95) = (
                k.m.i32(0),
                k.m.i32(1),
                k.m.i32(9),
                k.m.i32(15),
                k.m.i32(16),
                k.m.i32(80),
                k.m.i32(95),
            );
            let tid = k.m.call(k.b, f_tid, vec![k95]);
            let slot_live = k.m.bin(k.b, Bin::And, tid, k15);
            let slot_dead = k.m.bin(k.b, Bin::Add, slot_live, k16);
            let peer = k.m.bin(k.b, Bin::Xor, slot_live, k1);

            let dead_ptr = k.m.element(k.b, lds, slot_dead);
            k.m.store(k.b, dead_ptr, tid);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let v = k.m.call(k.b, k.reads, vec![tid, k0]);
            let ptr_w = k.m.element(k.b, lds, slot_live);
            k.m.store(k.b, ptr_w, v);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let ptr_r = k.m.element(k.b, lds, peer);
            let cross = k.m.load(k.b, ptr_r);
            k.m.call(k.b, k.writes, vec![cross, k0]);
            k.m.terminate(k.b, Term::Ret);

            k.m.optimise_with_flags(
                ALL,
                0,
                OptFlags {
                    dead_lds_barriers: dead_on,
                    ..OptFlags::default()
                },
                OptCtx {
                    wave_size: Some(64),
                    threads: Some([64, 1, 1]),
                    writes_guest_memory: true,
                },
            );
            count(&k.m)
        };

        assert_eq!(run_straight(false), (2, 2));
        assert_eq!(
            run_straight(true),
            (1, 1),
            "dead LDS store and its orphaned barrier must both drop"
        );

        // Negative control: WAR barrier inside a loop must be preserved.
        let mut lk = kit();
        let (i32t, void) = (lk.m.int(32), lk.m.void());
        let bty = lk.m.func_ty(void, vec![i32t, i32t]);
        let tty = lk.m.func_ty(i32t, vec![i32t]);
        let barrier = lk.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
        let f_tid = lk.m.function("dx.op.threadIdInGroup.i32", tty, Some(Attr::ReadNone), false);
        let arr = lk.m.array(64, i32t);
        let lds2 = lk.m.global("lds2", arr, 3);
        let (k0, k1, k9, k80, k95) = (
            lk.m.i32(0),
            lk.m.i32(1),
            lk.m.i32(9),
            lk.m.i32(80),
            lk.m.i32(95),
        );
        let hdr = lk.m.new_block();
        let exit = lk.m.new_block();
        let tid2 = lk.m.call(lk.b, f_tid, vec![k95]);
        let peer2 = lk.m.bin(lk.b, Bin::Xor, tid2, k1);
        let init_v = lk.m.call(lk.b, lk.reads, vec![tid2, k0]);
        lk.m.terminate(lk.b, Term::Br(hdr));
        let iv = lk.m.phi(hdr, i32t);
        let pw = lk.m.element(hdr, lds2, tid2);
        lk.m.store(hdr, pw, init_v);
        lk.m.call(hdr, barrier, vec![k80, k9]);
        let pr = lk.m.element(hdr, lds2, peer2);
        let lv = lk.m.load(hdr, pr);
        lk.m.call(hdr, barrier, vec![k80, k9]);
        lk.m.call(hdr, lk.writes, vec![lv, iv]);
        let iv_next = lk.m.bin(hdr, Bin::Add, iv, k1);
        lk.m.set_phi(iv, vec![(k0, lk.b), (iv_next, hdr)]);
        let cond = lk.m.cmp(hdr, pred::IULT, iv_next, k9);
        lk.m.terminate(hdr, Term::CondBr(cond, hdr, exit));
        lk.m.terminate(exit, Term::Ret);
        lk.m.optimise_with_flags(
            ALL,
            0,
            OptFlags {
                dead_lds_barriers: true,
                ..OptFlags::default()
            },
            OptCtx {
                wave_size: Some(64),
                threads: Some([64, 1, 1]),
                writes_guest_memory: true,
            },
        );
        let (st_loop, bar_loop) = count(&lk.m);
        assert_eq!(st_loop, 1);
        assert_eq!(bar_loop, 2, "loop WAR barrier must be preserved");
    }

    #[test]
    fn readonly_resource_classes_dedups_srvs_across_writes_and_respects_atomics() {
        let build = |with_uav_atomic: bool, readonly_on: bool| -> usize {
            let mut m = Module::default();
            let i32t = m.int(32);
            let i8t = m.int(8);
            let i1t = m.int(1);
            let f32t = m.float();
            let void = m.void();
            let handle = m.named_struct("dx.types.Handle", vec![]);
            let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let props_ty = m.named_struct("dx.types.ResProps", vec![i32t, i32t]);
            let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let ty_create = m.func_ty(handle, vec![i32t, bind_ty, i32t, i1t]);
            let ty_ann = m.func_ty(handle, vec![i32t, handle, props_ty]);
            let ty_raw = m.func_ty(res_ret, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            let ty_tex_store = m.func_ty(
                void,
                vec![i32t, handle, i32t, i32t, i32t, i32t, i32t, i32t, i32t, i8t],
            );
            let ty_out = m.func_ty(void, vec![i32t, i32t, i32t, i8t, i32t]);
            let ty_atom = m.func_ty(i32t, vec![i32t, handle, i32t, i32t, i32t, i32t, i32t]);
            let create_f = m.function("dx.op.createHandleFromBinding", ty_create, Some(Attr::ReadNone), false);
            let ann_f = m.function("dx.op.annotateHandle", ty_ann, Some(Attr::ReadNone), false);
            let raw_f = m.function("dx.op.rawBufferLoad.f32", ty_raw, Some(Attr::ReadOnly), false);
            let tex_store_f = m.function("dx.op.textureStore.i32", ty_tex_store, Some(Attr::NoUnwind), false);
            let out_f = m.function("dx.op.storeOutput.i32", ty_out, Some(Attr::NoUnwind), false);
            let atom_f = m.function("dx.op.atomicBinOp.i32", ty_atom, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);
            let b = m.new_block();
            let (k0, k1, k5, k16, k11, k68, k78, k139, k216, k217) = (
                m.i32(0),
                m.i32(1),
                m.i32(5),
                m.i32(16),
                m.i32(11),
                m.i32(68),
                m.i32(78),
                m.i32(139),
                m.i32(216),
                m.i32(217),
            );
            let k4 = m.i32(4);
            let (i8_0, i8_1) = (m.i8(0), m.i8(1));
            let b_false = m.bool(false);
            let u_i32 = m.undef(i32t);
            let tex_uav_kind = m.i32(1);
            let buf_uav_kind = m.i32(12);
            let srv_bind = m.aggregate(bind_ty, &[k0, k0, k0, i8_0]);
            let uav_bind = m.aggregate(bind_ty, &[k0, k0, k0, i8_1]);
            let srv_props = m.aggregate(props_ty, &[k11, k0]);
            let uav_props = m.aggregate(
                props_ty,
                &[if with_uav_atomic { buf_uav_kind } else { tex_uav_kind }, k0],
            );
            let h_srv0 = m.call(b, create_f, vec![k217, srv_bind, k0, b_false]);
            let h_srv = m.call(b, ann_f, vec![k216, h_srv0, srv_props]);
            let h_uav0 = m.call(b, create_f, vec![k217, uav_bind, k0, b_false]);
            let h_uav = m.call(b, ann_f, vec![k216, h_uav0, uav_props]);
            let args = vec![k139, h_srv, k16, u_i32, i8_1, k4];
            let l1 = m.call(b, raw_f, args.clone());
            let e1 = m.extract(b, l1, 0);
            let x1 = m.cast(b, Cast::Bitcast, e1, i32t);
            if with_uav_atomic {
                m.call(b, atom_f, vec![k78, h_uav, k0, k16, u_i32, k1, u_i32]);
            } else {
                m.call(b, tex_store_f, vec![k68, h_uav, k0, k0, u_i32, x1, x1, x1, x1, i8_1]);
            }
            let l2 = m.call(b, raw_f, args);
            let e2 = m.extract(b, l2, 0);
            let x2 = m.cast(b, Cast::Bitcast, e2, i32t);
            let sum = m.bin(b, Bin::Add, x1, x2);
            m.call(b, out_f, vec![k5, k0, k0, i8_0, sum]);
            m.terminate(b, Term::Ret);
            m.optimise_with_flags(
                ALL,
                0,
                OptFlags {
                    readonly_loads: readonly_on,
                    ..OptFlags::default()
                },
                OptCtx {
                    writes_guest_memory: false,
                    ..OptCtx::default()
                },
            );
            m.blocks[b]
                .body
                .iter()
                .filter(|&&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if V::Func(*f) == raw_f))
                .count()
        };

        assert_eq!(build(false, false), 2, "buffer load reuse disabled by default");
        assert_eq!(
            build(false, true),
            1,
            "buffer load reused across textureStore when readonly_loads=true"
        );
        assert_eq!(
            build(true, true),
            2,
            "buffer load must NOT be reused when a buffer atomic is present"
        );
    }
}
