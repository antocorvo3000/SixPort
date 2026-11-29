# Shader translation overhead

## Report

Both offline passes emitted and paired **25,696 programs** from 26,096 decoded programs. The sample includes 25,684 programs from the shader pack and 12 from the title executable. Those programs contain **40,541,099 GFX10 instructions**. The baseline emitted **99,758,180 DXIL instructions**, including block terminators, for a ratio of 2.46 to 1.

The passes used the same build, 64-lane host wave support and a view heap null slot of 2,097,151. Both enabled `VICTORY_SMEM_VECTOR_LOAD=1`, `VICTORY_OPT_HOST_TABLES_PURE=1`, `VICTORY_SMEM_CBV_ROWS=1`, `VICTORY_OPT_LICM=1`, `VICTORY_OPT_NARROW64_BITS=1` and `VICTORY_SHADER_OPT_EXTRA=all`. The three new switches were the only settings varied. The diagnostics stayed in a separate temporary directory.

### Baseline cost

The ranking covers instructions attributed to lowering sites after optimization. The categories include operations that implement the original shader, such as payload reads and LDS accesses. Other instructions include shader-body arithmetic, I/O and control flow. The cost estimate uses static weights of 16 per barrier, 8 per resource memory operation or dimensions query, 4 per LDS or wave operation, 2 per handle creation, division, remainder or 64-bit integer result, and 1 per other instruction.

| Instruction rank | Lowering category | DXIL instructions | Estimated cost units | Cost rank |
| ---: | --- | ---: | ---: | ---: |
| 1 | Buffer-format unpacking and conversion | 3,561,978 | 3,973,285 | 2 |
| 2 | EXEC mask emulation | 3,398,220 | 3,400,134 | 3 |
| 3 | Scalar ALU lowering | 2,523,902 | 2,601,248 | 5 |
| 4 | Descriptor handles and heap indexing | 2,274,921 | 2,955,933 | 4 |
| 5 | Raw payload reads outside other lowering categories | 1,638,506 | 13,108,048 | 1 |
| 6 | LDS lowering | 1,029,353 | 1,573,918 | 6 |
| 7 | Bounds and clamps | 585,304 | 585,304 | 7 |
| 8 | Loop iteration limits | 290,484 | 290,484 | 10 |
| 9 | Memory directory and fault recording (`SLOT_MEMORY`) | 186,844 | 340,297 | 9 |
| 10 | Host user-data reads | 172,967 | 489,837 | 8 |
| 11 | Image format conversions | 145,517 | 145,517 | 11 |
| 12 | Dynamic CBV component selection | 92,833 | 92,833 | 12 |
| 13 | Waterfall lowering and non-uniform descriptor selection | 39,276 | 52,358 | 13 |
| 14 | View stride and format tables (`SLOT_STRIDES`, `SLOT_TABLE_STRIDES`) | 18,779 | 46,390 | 14 |
| 15 | Explicit wide address offsets and carry | 9,852 | 9,852 | 15 |
| 16 | View address table (`SLOT_VIEW_ADDRESSES`) | 70 | 159 | 16 |

- The 2,891,650 traced descriptor operands incurred 0.79 DXIL instructions each in the descriptor category. Across the corpus there were 730,423 handle creations, 737,452 annotations and 12,709 raw metadata reads. The waterfall analysis identified 22,574 compare sites and emitted 22,135 non-uniform heap handles. These are static sites. Individual lane selections and driver-generated waterfall iterations occur at runtime.
- The 2,085,846 original non-descriptor memory reads emitted 1,689,321 raw payload calls, or 0.81 per original read. The input count includes reads lowered as constant-buffer or typed reads. In 2,980 programs, payload raw calls exceeded original memory reads by a combined 24,533.
- The input contained 6,258,416 scalar opcodes and 121,305 LDS opcodes. The scalar category counts the surviving DXIL emitted for scalar ALU operations. Whether each value executes once per wave or per lane depends on the backend. The wide-address category counts explicit address-offset carry arithmetic. Address computations inherited from GFX10 may appear under scalar or shader-body instructions.

### Changes and verification

- `VICTORY_OPT_NORM_FIRST_BIT=1` derives the normalized buffer conversion's rounding shift from the leading bit. Existing rounding and endpoint behavior are preserved, with a direct endpoint case for the one-bit magnitude. Buffer-format lowering fell by **371,301 instructions**, or **10.42%**.
- `VICTORY_OPT_EXEC_SELECTS=1` folds nested guarded writes when the predicates prove that an inner result is covered. The EXEC category fell by **3,909 instructions**.
- `VICTORY_OPT_CBV_DYNAMIC_ROWS=1` shares CBV row reads across adjacent dwords and handles 32-bit byte-address wrap. Dynamic component selection fell from **92,833 to 15,264 instructions**, and CBV load calls fell from **531,910 to 526,573**.
- All three switches default to off and participate in both translation cache fingerprints.

All three before-and-after dispatch tests passed on the card and WARP, including with the shared settings used for the corpus. They covered signed and unsigned normalized formats, nested EXEC predicates, and 2-, 4-, 8- and 16-dword CBV reads across every starting component and 32-bit address wrap. Both randomized optimizer suites passed with `VICTORY_OPT_EXEC_SELECTS=1` over 400 seeds and six input sets per seed. The cache fingerprint and existing SMEM vector and CBV row regressions also passed.

### Expected saving

| Stage | DXIL before | DXIL after | Removed |
| --- | ---: | ---: | ---: |
| Vertex | 2,301,680 | 2,228,292 | 73,388 |
| Pixel | 42,198,779 | 42,182,239 | 16,540 |
| Mesh | 21,124,491 | 20,839,202 | 285,289 |
| Compute | 34,133,230 | 34,049,283 | 83,947 |
| **Total** | **99,758,180** | **99,299,016** | **459,164 (0.46%)** |

The static count fell in **10,696 programs**, with a median of **30 instructions removed** in those programs and zero increases in the corpus. The estimated work across the attributed categories fell by **1.53%**. The title's invocation mix and the driver's lowering determine the effect on GPU time. Frame-time impact is unmeasured.

READY TO MERGE: 154a4c510bb8355cea53ef80e5e15131f3da1488
