//! Keep GPU clocks up during gaps between title submissions.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

const QUIET_MS: u64 = 250;
const TURN_MS: u64 = 20_000;

// One group, with enough dependent operations to keep the compute queue
// busy between draws. Its only output is a private 256-byte buffer.
const COUNT: &str = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer sum : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint x = id.x;
    [loop] for (uint i = 0; i < 400000u; i++) x = x * 1664525u + 1013904223u;
    sum.Store(id.x * 4u, x);
}
"#;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Off,
    On,
    Turns,
}

impl Mode {
    fn parse(value: Option<&str>) -> Self {
        match value {
            Some("1") => Self::On,
            Some("turns") => Self::Turns,
            _ => Self::Off,
        }
    }

    fn active(self, last: u64, now: u64) -> bool {
        self != Self::Off
            && last != 0
            && now.saturating_sub(last) < QUIET_MS
            && self.in_on_turn(now)
    }

    fn in_on_turn(self, now: u64) -> bool {
        self != Self::Turns || now.saturating_sub(1) / TURN_MS % 2 == 1
    }
}

fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    // Reserve 0 for "no submission yet".
    START.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

/// Called after title lists go onto the direct queue. The host device and
/// the worker both live for the process.
pub(super) fn sent(device: &ID3D12Device) {
    static MODE: OnceLock<Mode> = OnceLock::new();
    static LAST: AtomicU64 = AtomicU64::new(0);
    static STARTED: std::sync::Once = std::sync::Once::new();
    let mode =
        *MODE.get_or_init(|| Mode::parse(std::env::var("VICTORY_CARD_AWAKE").ok().as_deref().or(Some("1"))));
    if mode == Mode::Off {
        return;
    }
    LAST.store(now_ms(), Ordering::Relaxed);
    STARTED.call_once(|| {
        let device = device.clone();
        let worker = std::thread::Builder::new()
            .name("victory-card-awake".into())
            .spawn(move || {
                let mut on = mode.in_on_turn(now_ms());
                tracing::info!(?mode, on, "GPU keep-awake worker starting");
                let result = run(&device, || {
                    let now = now_ms();
                    let turn = mode.in_on_turn(now);
                    if turn != on {
                        on = turn;
                        tracing::info!(on, "GPU keep-awake turn");
                    }
                    Some(mode.active(LAST.load(Ordering::Relaxed), now))
                });
                if let Err(error) = result {
                    tracing::warn!(%error, "GPU keep-awake worker stopped");
                }
            });
        if let Err(error) = worker {
            tracing::warn!(%error, "could not start GPU keep-awake worker");
        }
    });
}

/// `wanted` returns whether to submit work, or `None` to drain and stop.
fn run(
    device: &ID3D12Device,
    mut wanted: impl FnMut() -> Option<bool>,
) -> windows::core::Result<u64> {
    let code = super::compile(
        COUNT,
        windows::core::s!("main"),
        windows::core::s!("cs_5_1"),
    )?;
    // SAFETY: all objects are private to this queue and held until the fence
    // covers the last dispatched list. Each closed list is reused only
    // after its previous execution finished.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
        let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        };
        let pso: windows::core::Result<ID3D12PipelineState> =
            device.CreateComputePipelineState(&desc);
        std::mem::ManuallyDrop::drop(&mut desc.pRootSignature);
        let pso = pso?;
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        })?;
        let mut sum: Option<ID3D12Resource> = None;
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                CreationNodeMask: 1,
                VisibleNodeMask: 1,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 256,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut sum,
        )?;
        let sum = sum.ok_or_else(windows::core::Error::empty)?;
        crate::card_ledger::watch_committed(&sum, crate::card_ledger::AWAKE);
        let allocator: ID3D12CommandAllocator =
            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
        let mut lists = [None, None];
        for entry in &mut lists {
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, &pso)?;
            list.SetComputeRootSignature(&root);
            list.SetComputeRootUnorderedAccessView(0, sum.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
            list.Close()?;
            *entry = Some(list.cast::<ID3D12CommandList>()?);
        }
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let event = CreateEventW(None, false, false, None)?;
        let wait = |value| -> windows::core::Result<()> {
            if fence.GetCompletedValue() < value {
                fence.SetEventOnCompletion(value, event)?;
                loop {
                    match WaitForSingleObject(event, 1000) {
                        WAIT_OBJECT_0 => break,
                        WAIT_TIMEOUT => device.GetDeviceRemovedReason()?,
                        _ => return Err(windows::core::Error::from_thread()),
                    }
                }
            }
            device.GetDeviceRemovedReason()
        };
        let result = (|| {
            let mut value = 0u64;
            while let Some(active) = wanted() {
                if !active {
                    std::thread::sleep(Duration::from_millis(2));
                    continue;
                }
                // Bound queue depth to two so work stops promptly when idle.
                if value >= 2 {
                    wait(value - 1)?;
                }
                queue.ExecuteCommandLists(std::slice::from_ref(&lists[(value % 2) as usize]));
                value += 1;
                queue.Signal(&fence, value)?;
            }
            wait(value)?;
            Ok(value)
        })();
        let _ = CloseHandle(event);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn card_awake_is_opt_in_and_stops_after_quiet_or_during_off_turn() {
        assert_eq!(Mode::parse(None), Mode::Off);
        assert_eq!(Mode::parse(Some("0")), Mode::Off);
        assert_eq!(Mode::parse(Some("invalid")), Mode::Off);
        assert_eq!(Mode::parse(Some("1")), Mode::On);
        assert_eq!(Mode::parse(Some("turns")), Mode::Turns);
        assert!(!Mode::Off.active(1, 1));
        assert!(!Mode::On.active(0, 1));
        assert!(Mode::On.active(1, QUIET_MS));
        assert!(!Mode::On.active(1, QUIET_MS + 1));
        assert!(!Mode::Turns.active(TURN_MS, TURN_MS));
        assert!(Mode::Turns.active(TURN_MS, TURN_MS + 1));
        assert!(!Mode::Turns.active(2 * TURN_MS, 2 * TURN_MS + 1));
    }

    #[test]
    fn card_awake_compute_lists_execute_and_drain() {
        let Some(host) = super::super::host() else {
            return;
        };
        let mut active = [false, true, true, true].into_iter();
        assert_eq!(run(&host.device, || active.next()).unwrap(), 3);
    }
}
