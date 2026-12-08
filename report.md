# 第四届全国先进计算技术创新大赛（海光赛题）技术报告
## 《大模型算子在 DCU 上的高性能实现与极限优化》

> **硬件平台**：海光 DCU BW1000（`gfx936:sramecc+:xnack-`，80 CU，64 GB HBM，DTK 26.04）  
> **交付仓库**：`/root/private_data/operator-challenge`  
> **合规状态**：核心计算 100% 自研 HIP C++ / 原生 `v_mmac_f32_16x16x16_bf16` Kernel，零 `rocBLAS` / `hipBLASLt` / `MIOpen` / `F.grouped_mm` 依赖；全部 **120 / 120** 官方用例 100% 精度通过；全部 **30 / 30** Kernel 经 `llvm-readelf --notes` 与 `rocprof` 双重验证零 VGPR 溢出（`private_segment_fixed_size = 0`, `scr = 0`）。

---

## 1. 执行摘要与总体成果

本项目面向海光 DCU BW1000（`gfx936`）从零独立搭建工程基础设施，并历经 **Round 1（Phase 0–5 基础攻坚）** 与 **Round 2（深度架构重构与极限调优）** 两轮完整迭代，对 **Flash-KDA（40%）**、**Group-GEMM（30%）** 与 **Flash-Grouped-MoE（30%）** 三大核心大模型前向算子开展了硬件计数器驱动的闭环优化。

| 算子（权重） | 最终版本 | 正确性通过 | 关键精度（与阈值对比） | Round 1 成绩 | **Round 2 最终性能与加速比** | 溢出与合规 |
| --- | --- | --- | --- | --- | --- | --- |
| **Flash-KDA (40%)** | **V5** (`build/flash_kda.so`) | **60 / 60** (`chunk=16 & 32`) | `cos_diff ≤ 4.64e-5`（`< 1e-4`）；gated `none` `amax ≤ 7.32e-4` | V3: `fixed_8192` `9.08 ms`, `varlen_15360` `14.26 ms` | **`fixed_8192`: `7.22 ms` med / `6.83 ms` min (`59.5×–63.0×`)**；**`varlen_15360`: `11.56 ms` / `11.25 ms` min (`45.8×`, `0.75 µs/tok`)**；全量 **`38.8×–63.4×`**（较 V3 再提速 **1.23×–1.33×**） | 7/7 Kernel `priv=0`, `scr=0`, 零 Vendor BLAS |
| **Group-GEMM (30%)** | **V11** (`build/group_gemm_ext.so`) | **48 / 48** (`16×NT/NN/TN`) + 4 非对齐边界 | `allclose` 全过，`rel_res = 3.38e-5 .. 5.66e-5`（`≤ 1e-3`） | V9: `gg10` `147.4 / 98.9 TF`, `gg12` `67.8 / 59.8 TF` | **`NT-view` 官方布局 9/14 超越 `hipBLASLt`**：`gg10` **`200.5 TF`**、`gg8` **`192.5 TF`**、`gg13` **`179.0 TF`**、`gg12` **`149.9 TF` (2.51× vs V9)**、`gg14` **`118.9 TF` (+55% 超 hipBLASLt)**、`gg1–5` **`35.6–36.5 TF`** | 9/9 Kernel `priv=0`, `scr=0`, 零 Vendor BLAS |
| **Flash-Grouped-MoE (30%)** | **V4** (`build/flash_grouped_moe_ext.so`) | **12 / 12** (`case01..12`) + 4D/`E=512`/非64边界 | `fail_ratio = 0.00e+00 .. 2.72e-8`（`< 0.01`，优于阈值 360,000×），零 NaN/Inf | V2: `case01` `11.28 ms`, `case06` `95.73 ms`, `case10` `99.60 ms` | **`case01`: `8.15 ms` (`12.1×`)**；**`case03`: `7.62 ms` (`13.8×`, 达 84% HBM 极限)**；**`case05`: `28.46 ms` (`13.9×`)**；**`case06`: `51.13 ms` (`8.0×`, `1.87×` vs V2)**；**`case10`: `42.27 ms` (`9.5×`, `2.36×` vs V2)**；**`case12`: `52.08 ms` (`7.7×`, `1.99×` vs V2)**；峰值显存 `≤ 31.65 GiB` | 14/14 Kernel `priv=0`, `scr=0`, 零 Vendor BLAS |

---

## 2. BW1000（`gfx936`）微架构深度探测与关键硬件发现

### 2.1 基础硬件规格、可用内建指令与屋顶线实测

| 属性 | 实测值 | 证据来源 |
| --- | --- | --- |
| 架构 / Chip ID | `BW` / `gfx936:sramecc+:xnack-` (`0x6320`, rev 1) | `rocminfo`, `build/test_mma_smoke` |
| CU / SIMD / SE | 80 CUs, 4 SIMDs/CU, 8 SEs, Wavefront = 64 | `rocminfo` |
| 片上存储与 HBM 实测带宽 | 64 KB LDS/CU (32 banks × 4B), 32 KB L1/CU, 8 MB L2；大张量（0.5–4.0 GB）实测 HBM 读峰值 **`1,256–1,269 GB/s`**、读+写拷贝峰值 **`1,358 GB/s`** | `hipGetDeviceProperties`, PyTorch 4 GB 带宽基准 |
| 显存与核频 | 64.0 GB HBM (`65,759,924 KB`), 1500 MHz, 1000 W TDP | `hy-smi`, `prof_out/peak/` |
| 原生矩阵核峰值 | **`388.42 TFLOPS`**（纯 `v_mmac_f32_16x16x16_bf16` 发射峰值） | `build/bench_peak` |
| 单自研 GEMM 实测峰值 | **`233.5 TFLOPS`**（`1024`-thr `256×256×64` NT）、**`221.0 TFLOPS`**（`16×32` Preshuffle 零 B-LDS）、**`214.8 TFLOPS`**（`v_perm_b32` 转置 `B_T=true`） | Round 2 单核屋顶线微基准 |
| Round 2 前置 ISA 核查 | ① `gfx936` 仅具备 `v_mmac_f32_16x16x16_bf16`（无 `32×32×8` 或 `16×16×32`）；② 无 `v_cvt_pk_bf16_f32`，但支持 **`v_perm_b32`（`__builtin_amdgcn_perm`）** 实现单指令无分支双 BF16 打包（`pack2_bf16_rn_fast`）与寄存器内 4×4 转置；③ 移除全局 `-ffp-contract=off` 解锁 `v_fma_f32` 在全部三大算子上 100% 精度无损且显著降 VALU；④ 容器内不存在 `xprof`（已全盘核查 `/opt /usr /public`） | `/opt/dtk/include/du_mma.hpp`, `src/common/mma_gfx936.hpp`, Round 2 Step 0 探针 |

原生指令 `v_mmac_f32_16x16x16_bf16`（`__builtin_amdgcn_mmac_f32_16x16x16bf16`）经 `build/test_mma_smoke`（`prof_out/smoke.csv`）验证的准确 lane 映射（`lane = threadIdx.x & 63`, `l_lo = lane & 15`, `l_hi = lane >> 4`）：
- **A (`16×16`, row-major `[M, K]`)**：`row = l_lo`，`k = 4*l_hi + {0,1,2,3}`（单条 64-bit 加载）
- **B (`16×16`, NT row-major `[N, K]`)**：`col = l_lo`，`k = 4*l_hi + {0,1,2,3}`（单条 64-bit 加载）
- **C/D (`16×16`, FP32 `float4`)**：`row = l_lo`，`col = l_hi + {0, 4, 8, 12}`（列步长为 4，写回前需 4-shuffle XOR `transpose4` 转置为连续 4 元素后 `pack2_bf16_rn_fast` 64-bit `uint2` 合并写回）

### 2.2 五项决定性的微架构深度发现

1. **BW1000 扩展 arch-VGPR 文件（实测 `>= 640` arch VGPRs/SIMD）与 DTK 26.04 Clang 编译陷阱**
   - **实机验证**：BW1000 远超 LLVM 默认的 256 VGPRs/SIMD 模型——实测 `1024` 线程块（4 waves/SIMD）可在高达 **160 VGPRs/wave（640 VGPRs/SIMD）** 下零溢出运行（超过 ~230 VGPRs 才会触发 `HSA_STATUS_ERROR_OUT_OF_REGISTERS`）；`512` 线程双 WG/CU 亦可在 152–160 VGPRs/wave 下 4 waves/SIMD 零溢出满载运行。
   - **编译陷阱与根治**：严禁对 `1024` 线程 Kernel 使用 `--gpu-max-threads-per-block=1024` 或 `amdgpu_flat_work_group_size(..., 1024)`（LLVM 会强行压制到 64 VGPRs 并产生 448 B 溢出、性能跌至 8 TF）。正确做法是对 `512`/`1024` 线程宽瓦片省略 `__launch_bounds__`，并在入口插入 `uint32_t tid = threadIdx.x; asm volatile("" : "+v"(tid));` 阻断 Clang 按 256 线程常量折叠 `threadIdx.x >> 8`。同时将 `i = *s_next` 等块级变量经 `__builtin_amdgcn_readfirstlane` 标量化到 SGPR（注意低 32 位地址必须先强转 `uint32_t` 再扩至 `uint64_t`，防止有符号 `int` 符号扩展），单次即可释放 25–35 VGPRs。
   - **本地数组栈溢出陷阱**：`#pragma unroll 1` 搭配对局部结构体/数组的动态下标访问会导致 LLVM 分配 `alloca` 私有栈（`private_segment_fixed_size = 32`）。使用 `/opt/dtk/llvm/bin/llvm-readelf --notes` 直接解析 `.o` 中嵌合 AMDGPU ELF 元数据，1 秒即可在编译期铁律把关 `private_segment_fixed_size = 0`。

2. **2 的幂次步长触发 32 KB L1 Set-Thrashing 与 HBM Channel Camping 及根治**
   - **L1 冲突**：`BK = 32`（4 线程/行 = 64 B/行，每 wave 跨 16 行）在 `K = 4096 / 8192` 时 16 行全部映射到 32 KB L1 同一 Set，性能暴跌 2.2×–3.8×。升级至 **`BK = 64`（8 线程/行 = 128 B/行）** + 完整无冲突 XOR Swizzle **`swz8(r, q) = q ^ (r & 7) ^ ((r >> 3) & 7)`**（行偏移 `+16→^2, +32→^4, +64/+128→不变`，零进位且兼容 `B_T=true` 4 行步长 `ds_write_b64`）彻底根除 L1 与 LDS Bank 冲突。
   - **HBM Channel Camping**：在 MoE V3 中，原始 `[E, N_nb, K32, 2, 64]` Preshuffle 布局在 `H=4096` 下相邻 `ib` 跨度恰好为 `256 KB (2^18 B)`，导致 `G1T16` 带宽仅 `695 GB/s`。V4 改用 **Tile-Contiguous `[E, nt, K32, 16, 64]` 布局**，使每个 K 步的 16 个 `16×32` 块（16 KB）100% 物理连续线性流读，带宽一跃逼近实机 `1,256 GB/s` 物理极限（`G2` 达 `1,158 GB/s = 92.2%` 屋顶线，`G1` 达 `1,054 GB/s = 84.0%` 屋顶线）。

3. **无分支 `v_perm_b32` 打包与寄存器内 4×4 `B_T=true` 转置**
   - 在 `src/common/mma_gfx936.hpp` 中新增无 NaN 分支热路径 `f32_to_bf16_rn_fast` 与基于 `__builtin_amdgcn_perm(ub, ua, 0x07060302u)` 的 `pack2_bf16_rn_fast`，三大算子热路径 VALU 指令显著下降。
   - 在 Group-GEMM V11 中，针对 `B_T = true`（`NT-view` 官方布局 / `NN` / `TN`），在寄存器内通过 `v_perm_b32` 完成 4×4 BF16 原地转置后以 `uint2` 写入 `swz8` LDS，彻底消灭全部 `ds_read_u16`，使 `B_T = true` 读取 100% 升级为 `ds_read_b128`（单核峰值达 **`214.8 TF`**，`NT-view` `gg10` 从 V9 的 `98.9 TF` 暴涨至 **`200.5 TF`**！）。

4. **严禁跨 Kernel 拆分同一分组/专家（Single-Tier per Group / Expert）**
   - Round 1 的二进制余数拆分（`decomp_m`）虽然填满了大瓦片，但会将略超瓦片边界的分组（如 Group-GEMM `gg12` 中 63 组 `M=130` 拆给 `T128+T32`，或 MoE `case06`/`case10` 中 `m=404..574` 拆给 `W256+W128+T64`）分发到 **2–3 个串行独立 Kernel**，导致 **7.5–14.1 GB 权重从 HBM 被整遍重读 2×–3×**！
   - Round 2 全面转向 **Single-Tier per Group/Expert + Wave-Level 尾部跳过（`active_w` / `only_x0`）**：每个分组/专家仅归属唯一最适配的 Tier，同专家的多个 M-tile 通过 `mt` 内层调度并发执行、在 8 MB L2 中 100% 共享权重，彻底消除跨 Kernel HBM 重读——直接驱动 `gg12` 从 `59.8 → 149.9 TF`（**2.51×**）、MoE `case10` 从 `99.60 → 42.27 ms`（**2.36×**）。

5. **MoE `1e-3` 严格精度下的顺序 K `16×32` Preshuffle 对齐**
   - MoE 评测门槛 `|a - e| > 1e-3 * |e|` 严于 1 个 BF16 ULP（`7.8e-3`），交错 K 累加（`{0..3, 8..11, 16..19, 24..27}`）会使 1.5% 的输出元素偏移 1 BF16 ULP（`fail_ratio = 1.57e-2 > 0.01`）。
   - V4 在计时外 Preshuffle 阶段将每条 lane 的 `uint4` 精确重排为 `.lo = W[row, kb*32 + 0 + hi*4..+3]`（顺序 `k = 0..15`）与 `.hi = W[row, kb*32 + 16 + hi*4..+3]`（顺序 `k = 16..31`），并在 GEMM 主循环用顺序 K `ds_read_b64` 匹配 `v_mmac` 累加序，**零性能代价**将 `fail_ratio` 从 `1.57e-2` 压降 500,000 倍至 **`0.00e+00 .. 2.72e-8`**！

---

## 3. 算子 1：Flash-KDA 前向算子优化（权重 40%）

### 3.1 数学语义与 V5 双入口架构（完整支持 `chunk=16` 与 `chunk=32`）

源码位于 `src/flash_kda/{flash_kda_types.h, flash_kda_kernels.hip, binding.cpp}`，编译产物 `build/flash_kda.so`。核心代数拆解将块内递推解耦为：
$$U = U_{\text{base}} - W_{\text{wy}} S^T, \qquad U_{\text{base}} = \mathrm{INV}\cdot(\beta \odot v), \qquad W_{\text{wy}} = \mathrm{INV}\cdot(\beta \odot k_{\text{dec}})$$

**Round 2（V3 → V4 → V5）核心突破**：
1. **完整补齐防溢出 `chunk = 32` 入口（60 / 60 PASS）**：
   - 修复 V3 硬编码拒绝 `chunk != 16` 的赛题泛化风险，同时支持 `chunk = 16` 与 `chunk = 32`。
   - 针对 `chunk = 32` 时 `-g_cumsum` 最坏可达 `~230` 导致 `exp2f(-g_cumsum)` 上溢的问题，全面改用**移位非正指数对数差值法**：块内 $L_{ij}$ 与 $M_{qk,ij}$ 按 16 行子块相对 `G_mid` 做安全重标定（指数恒 $\le 0$），`k_res = k * exp2f(g_total - g_cumsum)` 恒不溢出，30 个 `chunk=32` 用例全部达到 `cos_diff ≤ 4.64e-5 < 1e-4`、零 NaN/Inf。
2. **Stage 1 重构（`4.25 ms → 3.20 ms`, `VALU` 369.7M → 227.4M `-38.5%`, `LDS` 42.0M → 18.0M `-57.0%`）**：
   - 淘汰 V3 的标量循环 + 4 次 `__syncthreads()` 下三角求逆，改用 **12 条 FP32 `v_mmac` 4 步倍增求逆**（块同步砍半，Wave 间并行无闲置）；
   - 全面应用无分支 `f32_to_bf16_rn_fast` / `pack2_bf16_rn_fast` 并移除 `-ffp-contract=off`，彻底消灭 16-bit 标量 `ds_read_u16`；
   - 将中间 Workspace 重排为 **512B 对齐的 `[chunk, head]` 分块布局**，极大提升 Stage 1 写合并率与 Stage 2 L2 空间局部性。
3. **Stage 2 Shared-LDS 4-Wave 重构（`4.76 ms → 3.57 ms` on `C=16`, `3.03 ms` on `C=32`, `VALU` 243.7M → 149.6M `-38.6%`）**：
   - 实现 `kda_stage2_shared_kernel<64>`（`15,872 B` LDS，88 VGPR，`scr = 0`），配合异步寄存器双缓冲预取隐藏 Workspace HBM 读取延迟，并通过 `pack2_bf16_rn_fast` 消除状态更新与写回的标量转换瓶颈。
4. **负优化验证与理性舍弃记录**：
   - 实测验证了单核全融合（Stage 1 + Stage 2 融合）与 `kDV = 32`（1-wave/block）方案：前者因单核无法跨时间步并行暴露 512 块串行度导致整体变慢，后者因 `W_wy/Q/KresT` 重复加载 2× 造成带宽受限；均依据实测数据果断舍弃，保留实测最优的 V5 架构。

### 3.2 Flash-KDA 优化演进与全量 10 用例性能对比（`bf16`，`test/baselines/flash_kda_v5.json`）

| 测试用例 (`H=96, D=128`) | Baseline (ms) | V3 (ms) | V4 (ms) | **V5 med / min (ms)** | **µs / tok** | **vs Base** | **V5 / V3** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_271` | 16.515 | 0.346 | 0.292 | **0.264 / 0.264** | 0.97 | **62.5×** | **1.31×** |
| `fixed_512` | 28.142 | 0.604 | 0.519 | **0.461 / 0.461** | 0.90 | **61.0×** | **1.31×** |
| `fixed_963` | 53.605 | 1.125 | 0.960 | **0.845 / 0.845** | 0.88 | **63.4×** | **1.33×** |
| `fixed_4096` | 215.444 | 4.557 | 3.980 | **3.435 / 3.434** | 0.84 | **62.7×** | **1.33×** |
| **`fixed_8192`** | 430.095 | 9.078 | 7.963 | **7.223 / 6.832** | **0.88 (min 0.83)** | **59.5× (min 63.0×)** | **1.26× (min 1.33×)** |
| **`fixed_16384`** | 850.778 | 18.113 | 16.025 | **14.066 / 14.032** | **0.86** | **60.5×** | **1.29×** |
| `varlen_15_256_31_1300` | 75.298 | 1.684 | 1.503 | **1.287 / 1.287** | 0.80 | **58.5×** | **1.31×** |
| `varlen_191_212_322_500` | 38.214 | 1.245 | 1.132 | **0.984 / 0.984** | 0.80 | **38.8×** | **1.27×** |
| **`varlen_1024_2048_4096_8192`** | 529.452 | 14.264 | 14.830 | **11.559 / 11.247** | **0.75 (min 0.73)** | **45.8× (min 47.1×)** | **1.23× (min 1.27×)** |
| `varlen_22_76_1000_2000` | 122.371 | 3.113 | 2.731 | **2.385 / 2.385** | 0.77 | **51.3×** | **1.31×** |

### 3.3 Flash-KDA V3 vs V5 `rocprof` 硬件计数器对比（`fixed_8192`，`prof_out/kda_v5/`）

| Kernel | 版本 | `wgr` | `lds (B)` | `vgpr` | `scr` | `SQ_INSTS_VALU` | `SQ_INSTS_LDS` | `SQ_INSTS_VMEM_RD` | 单次耗时 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `kda_stage1_prep_kernel` | V3 (`C=16`) | 256 | 15,360 | 60 | 0 | 369.67M | 41.98M | 1.23M | `4.250 ms` |
| `kda_stage1_prep_kernel` | **V5 (`C=16`)** | 256 | 16,384 | 64 | **0** | **227.43M (-38.5%)** | **18.04M (-57.0%)** | 1.23M | **`3.203 ms` (1.33×)** |
| `kda_stage2_recurrence/shared` | V3 (`C=16`) | 256 | 15,872 | 108 | 0 | 243.71M | 29.29M | 2.56M | `4.760 ms` |
| `kda_stage2_shared_kernel<64>` | **V5 (`C=16`)** | 256 | 15,872 | **88** | **0** | **149.61M (-38.6%)** | **27.23M (-7.0%)** | **2.46M (-3.9%)** | **`3.572 ms` (1.33×)** |
| `kda_stage1_c32 / stage2_c32` | **V5 (`C=32`)** | 256 | 20,992 / 18,432 | 104 / 88 | **0** | 243.67M / **91.27M** | 19.71M / **19.61M** | 1.20M / 2.51M | `4.208 ms` / **`3.026 ms`** |

---

## 4. 算子 2：Group-GEMM 算子优化（权重 30%）

### 4.1 V11 架构突破（对标 Tensile 黄金配置 + Single-Tier 根治 `gg12`）

源码位于 `src/group_gemm/{group_gemm_types.h, group_gemm_kernels.hip, binding.cpp, wrapper.py}`，编译产物 `build/group_gemm_ext.so`。

**Round 2（V9 → V10 → V11）核心重构**：
1. **Single-Tier per Group 调度（根治 `gg12`/`gg13`/`gg14` 同组权重重读）**：
   - 每个分组仅归属唯一 Tier：`1..32 → T32`、`33..96 → T64`、`97..128 → T128`、`m > 128 → T256`（非对齐奇数 `K/N` 自动经 `is_wide_ok` 路由至 `T32`/`T64` 兜底，保证 100% 泛化）。
   - `gg12` 中 63 个 `M=130/131` 分组不再被拆给 `T128 + T32` 两个独立 Kernel，改为由 **`T256` 单 Tile + `active_w` 跳过空 Wave + `only_x0` 尾部捷径**一次完成，7.5 GB 权重从 HBM 仅读 **1 遍**！
2. **四大满占用 16-Wave/CU 零溢出核心（9/9 Kernel 严格 `priv = 0, scr = 0`）**：
   - **`T256` (`256×256×64`, `wgr=1024`, 64 KB LDS, 144/152 VGPR, `scr=0`)**：对标 `Tensile` 的 16 waves/CU（4 waves/SIMD）高算力密度配方，单 GEMM 峰值达 **`233.5 TF` (NT) / `214.8 TF` (BT)**；
   - **`T128` (`128×256×32`, `wgr=512`, 25,088 B LDS → 2 WGs/CU = 16 waves/CU, 128 VGPR, `scr=0`)**：单 GEMM 峰值 **`211.1 TF`**；
   - **`T32` / `T64` 全面升级至 `BK=64`**（8 线程/行 = 128 B/行，20.5 KB / 24.5 KB LDS，120 / 156–160 VGPR，`scr=0`），彻底消灭小 M 场景 `K=4096` 的 L1 Set-Thrashing！
3. **`B_T = true`（`NT-view`/`NN`/`TN`）寄存器内 `v_perm_b32` 4×4 转置**：
   - 彻底消灭 V9 的 16-bit 标量 `ds_read_u16`，用 `__builtin_amdgcn_perm` 在寄存器内转置后经无冲突 `swz4`/`swz8` 写入 LDS，读取 100% 升级为 `ds_read_b128`；搭配 `transpose4` + `pack2_bf16_rn_fast` `uint2` 合并 Epilogue + 与 Epilogue 重叠的下一块 `atomicAdd`，使官方 `NT-view` 布局性能暴涨 **+70% – +154%**，**9 / 14 官方用例全面超越闭源 `hipBLASLt`**！
4. **负优化验证记录**：实测了 `B_T=false` 的 K-phase 交错（`k_off`）试图打散 8192B HBM Channel Camping，结果破坏了 A 的 L2 复用与硬件预取导致 `gg6/7/10` 降速 -14% 且诱发 `T128<true>` 溢出，立即回退。

### 4.2 Group-GEMM 全量 14+2 用例性能对比（`group_gemm_v11_nt_{contig,view}.json`）

> `hipBLASLt`（`F.grouped_mm`）为闭源 Vendor 库，仅作参考上限对比，严禁且未在提交算子中调用。**`NT-view` 为官方评测脚本 `grouped_gemm_ref.py` 的默认内存布局。**

| 用例 | `(G, M, N, K)` | `torch_loop` (TF) | `hipBLASLt` 参考 (TF) | V9 `NT-c` / `NT-v` (TF) | **V11 `NT-contig` (ms / TF)** | **V11 `NT-view` (ms / TF)** | `rel_res` | **V11 `NT-v` 亮点** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `gg1` | `(8, 256, 14336, 4096)` | 22.8 | 28.2 | 25.4 / 33.4 | **1.154 / 26.1** | **0.831 / 36.2** | `5.37e-5` | **超 hipBLASLt +28%** |
| `gg2` | `(16, 512, 14336, 4096)` | 23.1 | 29.6 | 25.6 / 33.8 | **2.274 / 26.4** | **1.646 / 36.5** | `5.66e-5` | **超 hipBLASLt +23%** |
| `gg3` | `(32, 1024, 14336, 4096)` | 23.2 | 31.2 | 25.8 / 34.5 | **4.541 / 26.5** | **3.296 / 36.5** | `5.18e-5` | **超 hipBLASLt +17%** |
| `gg4` | `(64, 2048, 14336, 4096)` | 23.3 | 31.8 | 25.7 / 34.7 | **9.043 / 26.6** | **6.648 / 36.2** | `5.34e-5` | **超 hipBLASLt +14%** |
| `gg5` | `(128, 4096, 8192, 2048)` | 11.2 | 26.4 | 25.1 / 33.7 | **5.240 / 26.2** | **3.864 / 35.6** | `4.21e-5` | **超 hipBLASLt +35%** |
| `gg6` | `(64, 8192, 14336, 4096)` | 87.8 | 129.7 | 102.0 / 97.5 | **9.921 / 97.0** | **7.361 / 130.7** | `5.35e-5` | **超 hipBLASLt (+34% vs V9)** |
| `gg7` | `(128, 16384, 7168, 2048)` | 37.7 | 90.2 | 79.3 / 85.4 | **5.181 / 92.8** | **3.845 / 125.1** | `4.19e-5` | **超 hipBLASLt +39%** |
| **`gg8`** | `(64, 32768, 8192, 2048)` | 116.5 | 217.8 | 130.2 / 87.5 | **6.095 / 180.4** | **5.713 / 192.5** | `4.39e-5` | **+120% vs V9 (2.20×)** |
| `gg9` | `(16, 3840, 14336, 4096)` | 123.7 | 194.3 | 120.6 / 93.1 | **3.326 / 135.6** | **2.840 / 158.8** | `5.35e-5` | **+71% vs V9 (1.71×)** |
| **`gg10`** | `(32, 15360, 14336, 4096)` | 180.2 | 273.9 | 147.4 / 98.9 | **9.717 / 185.6** | **8.997 / 200.5** | `5.34e-5` | **突破 200 TF (+103% vs V9)** |
| `gg11` | `(128, 8192, 7168, 2048)` | 19.1 | 41.1 | 38.4 / 39.8 | **5.544 / 43.4** | **4.392 / 54.8** | `4.18e-5` | **超 hipBLASLt +33%** |
| **`gg12`** | `(64, 16384, 14336, 4096)` | 125.1 | 188.1 | 67.8 / 59.8 | **16.393 / 117.4** | **12.838 / 149.9** | `5.23e-5` | **+151% vs V9 (2.51×)** |
| **`gg13`** | `(64, 61440, 14336, 4096)` | 189.2 | 255.7 | 122.0 / 84.7 | **43.198 / 167.0** | **40.303 / 179.0** | `5.29e-5` | **+111% vs V9 (2.11×)** |
| **`gg14`** | `(128, 32768, 4096, 1024)` | 21.4 | 76.9 | 50.9 / 46.9 | **2.618 / 105.0** | **2.312 / 118.9** | `3.38e-5` | **超 hipBLASLt +55% (2.54× vs V9)** |
| `empty_group` / `zipf_skew` | 边界 / 偏斜长尾 + `NN`/`TN` + 非对齐 `K=71,N=133` | — | — | PASS | **PASS** | **PASS** | `≤ 5.66e-5` | **48/48 + 4 边界全过** |

### 4.3 Group-GEMM V11 `rocprof` 证据（`prof_out/gg_v11/gg_v11.csv`）

| 代表性用例 & Kernel | `wgr` | `lds (B)` | `vgpr` | `scr` | `SQ_INSTS_VALU` | `SQ_INSTS_LDS` | `SQ_INSTS_VMEM_RD` | 单次耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gg1` (`small_gemm_bk64<32,true>`) | 256 | 20,992 | 120 | **0** | 13.99M | 4.42M | 2.09M | **`0.785 ms`** |
| `gg6` (`wide_gemm_128x256_bk32<true>`) | 512 | 25,088 | 128 | **0** | 215.28M | 49.58M | 18.61M | **`7.347 ms`** |
| `gg10` (`T128<true>` + `T256<true>`) | 512 / 1024 | 25,088 / 65,536 | 128 / 152 | **0 / 0** | 26.99M / 315.67M | 6.20M / 73.91M | 2.32M / 19.67M | `0.942 + 8.044 =` **`8.986 ms`** |
| `gg12` (`wide_gemm_256x256_bk64<true>`) | 1024 | 65,536 | 152 | **0** | 413.80M | 103.94M | 30.04M | **`12.836 ms`**（单 Kernel 零重读） |
| `gg13` (`wide_gemm_256x256_bk64<true>`) | 1024 | 65,536 | 152 | **0** | 1,443.32M | 344.51M | 97.63M | **`40.377 ms`** |

---

## 5. 算子 3：Flash-Grouped-MoE 前向算子优化（权重 30%）

### 5.1 V4 架构革命（Tile-Contiguous 顺序 K Preshuffle + 零 B-LDS + 融合 Gather + 零原子归约）

源码位于 `src/flash_grouped_moe/{moe_types.h, moe_kernels.hip, binding.cpp, submission.py}`，编译产物 `build/flash_grouped_moe_ext.so`。

**Round 2（V2 → V3 → V4）六大架构级革新**：
1. **计时外无损 `16×32` Tile-Contiguous 顺序 K 权重重排（`preprocess_weights`，耗时仅 0.027–0.047 s）**：
   - 将 `gate_up[E, 2I, H]` 重排为 **`[E, nt1, H32, 16, 64]` `uint4`**（Gate/Up 交错相邻、每 K 步 16 KB 物理线性连续、每 lane `.lo` 为顺序 `k=0..15`、`.hi` 为顺序 `k=16..31`），`down[E, H, I]` 重排为 **`[E, nt2, I32, 16, 64]` `uint4`**，并自动零填充至 `H_pad = align256(H), I_pad = align128(I)`（官方 `H=4096/7168, I=1280` 零额外字节，任意非 64 维度天然免边界分支）。
   - **兼容无修改评测框架的无损挂载设计**：在 `submission.py` 中将重排缓冲区作为 `_moe_preshuffled` 属性挂载在原始 Tensor 上并返回原 `(gate_up_proj, down_proj)` 引用——既不篡改原权重（支持任意顺序调用 Golden）、又使 `gu is gate_up` 恒为真（完美兼容未修改的 `benchmark_flash_grouped_moe.py:286` 显存释放）、峰值显存仅 `15.07–31.65 GiB << 64 GiB`，且若跳过 `preprocess_weights` 直接调用亦可自动回退实时重排。
2. **Direct-to-Register 权重直读（彻底消灭 B-LDS，4 Tier 全部 16–20 waves/CU，仅 1 次 `__syncthreads()`/BK=64）**：
   - 权重 B 经 1024 B 满合并 `global_load_dwordx4` 直接进入寄存器，LDS 100% 留给 **A 真·双缓冲**：
     - **`T16`**（`16×128act/256out×64`, 256 thr, 4 KB LDS, 88–96 VGPR, **5 WGs/CU = 20 waves/CU**, 4-Block 高 MLP 预取）；
     - **`T64`**（`64×128act/256out×64`, 256 thr, 16 KB LDS, 128 VGPR, **4 WGs/CU = 16 waves/CU**）；
     - **`W128`**（`128×128act/256out×64`, 512 thr, 32 KB LDS, 152–160 VGPR, **2 WGs/CU = 16 waves/CU**）；
     - **`W256`**（`256×128act/256out×64`, 1024 thr, 64 KB LDS, 152–160 VGPR, **1 WG/CU = 16 waves/CU**）。
   - 全部 14/14 Kernel 经 `llvm-readelf` 与 `rocprof` 双重验证 **`priv = 0, scr = 0`**！
3. **Single-Tier per Expert + `W128` 尾崖路由**：
   - 彻底消除 V2 中 `case05/06/10` 同专家跨 2–3 个 Kernel 重读 14 GB 权重的灾难；路由策略为 `1..16 → T16`、`17..64 → T64`、`65..128 | 257..384 | 513..640 → W128`（消除 `W256` 在 `m=257..305`/`513..574` 上 12/16 空闲 Wave 尾崖且保持 100% 单 Tier）、其余 `m > 128 → W256`。
4. **GEMM1 融合 X-Gather**：直接在 GEMM1 读 A 时按 `sorted_tok` 8 线程/行（128 B 满合并）读取 `x[tok, :]`，**彻底删除 `permuted_x`（省 1.91 GiB）与 `moe_gather_x_kernel`（省 3.36 ms）**。
5. **GEMM2 零原子合并写回 + 向量化 `moe_unpermute_reduce_kernel`**：彻底删除 `out_f32` 与随机高竞争 FP32 `atomicAdd`！GEMM2 经 `transpose4` + `pack2_bf16_rn_fast` 以 64-bit `uint2` 100% 合并写回 `routed_out[T*K, H]`，再由针对 `K=4/8` 展开并行预取的 `moe_unpermute_reduce_kernel` 一次完成 FP32 累加与 `uint4` 写回（`case06` 仅 `1.96 ms`，达 `1,072 GB/s = 79%` 拷贝峰值）。
6. **扩展至 `kMaxExperts = 512`**（512 线程 9 步 Hillis-Steele 前缀扫描），并通过 4D `[G, P, ...]`、`E=512`、免预处理直调与非 64 对齐（`H=136, I=72`）全部边界回归。

### 5.2 Flash-Grouped-MoE 全量 12 官方用例性能、显存与精度表（`test/baselines/moe_v4.json`）

| 用例 | `(T, H, K, dist)` | Baseline (ms) | V2 (ms) | V3 (ms) | **V4 最终 (ms / GiB)** | `fail_ratio` (`< 1e-2`) | **vs Base** | **V4 / V2** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `case01` | `(256, 4096, 4, uniform)` | 98.48 | 11.28 | 10.22 | **8.15 / 15.07** | `0.00e+00` (PASS) | **12.09×** | **1.38×** |
| `case02` | `(512, 4096, 4, uniform)` | 99.78 | 12.58 | 10.42 | **8.26 / 15.10** | `0.00e+00` (PASS) | **12.08×** | **1.52×** |
| **`case03`** | `(1024, 4096, 8, uniform)` | 105.33 | 17.00 | 9.88 | **7.62 / 15.22** | `0.00e+00` (PASS) | **13.83×** | **2.23×** |
| `case04` | `(2048, 4096, 8, uniform)` | 106.93 | 19.73 | 10.96 | **8.80 / 15.40** | `0.00e+00` (PASS) | **12.15×** | **2.24×** |
| **`case05`** | `(8192, 7168, 8, uniform)` | 394.48 | 63.08 | 31.51 | **28.46 / 28.74** | `1.70e-08` (PASS) | **13.86×** | **2.22×** |
| **`case06`** | `(16384, 7168, 8, uniform)` | 408.33 | 95.73 | 53.69 | **51.13 / 31.19** | `2.55e-08` (PASS) | **7.99×** | **1.87×** |
| **`case07`** | `(32768, 4096, 4, uniform)` | 298.13 | 55.34 | 30.25 | **28.45 / 20.35** | `0.00e+00` (PASS) | **10.48×** | **1.95×** |
| `case08` | `(1602, 4096, 8, uniform)` | 103.87 | 16.49 | 10.30 | **8.06 / 17.26** | `0.00e+00` (PASS) | **12.89×** | **2.05×** |
| `case09` | `(1225, 4096, 4, uniform)` | 100.57 | 15.79 | 10.68 | **8.32 / 17.22** | `0.00e+00` (PASS) | **12.09×** | **1.90×** |
| **`case10`** | `(15360, 7168, 8, uniform)` | 399.51 | 99.60 | 44.37 | **42.27 / 31.01** | `2.72e-08` (PASS) | **9.45×** | **2.36×** |
| **`case11`** | `(8192, 7168, 8, skew)` | 303.39 | 62.96 | 30.07 | **28.55 / 29.77** | `0.00e+00` (PASS) | **10.63×** | **2.21×** |
| **`case12`** | `(17920, 7168, 8, skew)` | 399.79 | 103.50 | 54.81 | **52.08 / 31.65** | `1.56e-08` (PASS) | **7.68×** | **1.99×** |

### 5.3 Flash-Grouped-MoE V4 `rocprof` 证据（`prof_out/moe_v4/{case01,case06,case12}.csv`）

| 场景 & 核心 Kernel | `grd` (WGs) | `wgr` | `lds (B)` | `vgpr` | `scr` | `SQ_INSTS_VALU` | `SQ_INSTS_VMEM_RD` | 单次耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `case01` `G1T16` / `G2T16` | 400 / 400 | 256 | 4,096 | 88 / 96 | **0** | — | — | `5.750 ms` / `2.344 ms`（合计 **`8.144 ms`**） |
| `case06` `moe_hist/scan/scatter` | 128 / 1 / 128 | 256 / 512 | 0–18,432 | 8–16 | **0** | 0.10M | 0.00M | `0.034 ms` |
| `case06` `G1W128` (`PsTile<128,512>`) | 160 | 512 | 32,768 | 152 | **0** | 587.48M | 51.04M | `20.808 ms` |
| `case06` `G1W256` (`PsTile<256,1024>`) | 80 | 1024 | 65,536 | 152 | **0** | 530.57M | 46.44M | **`13.251 ms`**（实测 `181.2 TF` 含 Gather+SwiGLU） |
| `case06` `G2W128` (`PsTile<128,512>`) | 160 | 512 | 32,768 | 160 | **0** | 346.61M | 27.13M | `7.849 ms` |
| `case06` `G2W256` (`PsTile<256,1024>`) | 80 | 1024 | 65,536 | 160 | **0** | 312.70M | 24.58M | **`7.274 ms`**（实测 `165.7 TF` 含权重乘+合并写） |
| `case06` `moe_unpermute_reduce` | 16,384 | 256 | 512 | 52 | **0** | 42.65M | 1.85M | **`1.964 ms`**（`1,072 GB/s`, 零原子操作） |
| `case12` `G1` (`T64+W128+W256`) | 320/160/80 | 256/512/1024 | 16K/32K/64K | 128/152/152 | **0** | 1,219.07M | 106.70M | `0.688 + 6.348 + 25.637 =` **`32.673 ms`** |
| `case12` `G2` (`T64+W128+W256`) + Reduce | 320/160/80/17920 | 256/512/1024 | 16K/32K/64K | 128/160/160/52 | **0** | 766.29M | 58.63M | `0.299 + 2.950 + 14.076 + 2.148 =` **`19.473 ms`** |

---

## 6. 全量正确性与零溢出验证汇总

| 算子 | 测试集与覆盖范围 | 通过数 | 观测最坏误差 | 赛题验收阈值 | ELF 溢出审计 |
| --- | --- | :---: | --- | --- | :---: |
| **原生矩阵核** | `16×16×16` & `64×64×64` vs FP64 CPU | **2 / 2** | `max_abs = 2.04e-6`, `max_rel = 7.77e-5` | `abs < 1e-2`, `rel < 1e-3` | `priv = 0` |
| **Flash-KDA V5** | 10 形状 × 3 状态模式 × **`chunk = 16 & 32`** | **60 / 60** | `cos_diff ≤ 4.64e-5`; gated `none` `amax ≤ 7.32e-4` | `cos_diff < 1e-4` | **7/7 `priv = 0`** (`max_vgpr=101`) |
| **Group-GEMM V11** | `16 cases`（`gg1..14 + empty + zipf`）× `NT/NN/TN` + 4 非对齐边界 | **48 / 48 (+4)** | `allclose` 全通过，`rel_res ≤ 5.66e-5` | `allclose(1e-2, 1e-1)` 且 `rel_res ≤ 1e-3` | **9/9 `priv = 0`** (`max_vgpr=160`) |
| **Flash-Grouped-MoE V4** | `case01..12` + 4D `[8,32]` + `E=512` + 免预处理直调 + `H=136,I=72` | **12 / 12 (+4)** | 官方 12 用例 `fail_ratio ≤ 2.72e-8`, 零 NaN/Inf, `≤ 31.65 GiB` | `fail_ratio < 0.01`, 显存 `< 64 GiB` | **14/14 `priv = 0`** (`max_vgpr=158`) |

---

## 7. Profile 证据链与基准 JSON 索引

全部 `rocprof` 硬件计数器采样与实测 JSON 均持久化归档于 `/root/private_data/operator-challenge/`：
- **Flash-KDA**：`test/baselines/flash_kda_{baseline,v1,v2,final,v4,v5}.json`；`prof_out/{kda_v1,kda_v2,kda_final,kda_v4,kda_v5}/`（最终 `kda_v5_c16.csv` 与 `kda_v5_c32.csv`）。
- **Group-GEMM**：`test/baselines/group_gemm_{baseline,final_nt_contig,final_nt_view,v11_nt_contig,v11_nt_view}.json`；`prof_out/{gg_v7,gg_final,gg_v11}/`（最终 `gg_v11.csv` 与 `gg_v11.stats.csv`）。
- **Flash-Grouped-MoE**：`test/baselines/moe_{baseline,v1,final,v3,v4}.json`；`prof_out/{moe_v1,moe_final,moe_v4}/`（最终 `case01.csv`, `case06.csv`, `case12.csv` 及其 `.stats.csv`）。

> 注：本容器经全盘核查无 `xprof`，且 DTK 26.04 的 `rocprof` 在 `gfx936` 上不支持采集 `TCC_*` 计数器（`TCC_HIT`/`TCC_MISS` 会触发 `Context Create failed`）；因此本报告使用 `tools/rocprof.sh` 采集完整的 `SQ_*` / `GRBM_*` / `vgpr` / `lds` / `scr` 证据链。

---

## 8. 合规声明与依赖披露

1. **零 Vendor 算子库计算**：全部三个交付扩展（`build/flash_kda.so`、`build/group_gemm_ext.so`、`build/flash_grouped_moe_ext.so`）的核心计算均为 100% 自研 HIP C++ Kernel，未使用 `rocBLAS`、`hipBLASLt`、`MIOpen`、`Composable Kernel` 或 `torch.nn.functional.grouped_mm`。`./build.sh` 与 `./test/verify_all.sh` 均自动执行 `readelf -d build/*.so | grep NEEDED | grep -iE 'rocblas|hipblas|miopen'` 断言零匹配。
2. **基线库申报**：`torch.mm` 与 `torch.nn.functional.grouped_mm`（底层 `libhipblaslt.so`）仅出现在未修改的 `baseline/` 评测脚本中用于产生对比基线与 Golden 真值，从未被提交算子调用。
3. **无作弊与准确计时**：提交算子绝不修改官方评测脚本或公共输入张量，不硬编码任何输出，全部在当前 PyTorch HIP stream 异步执行且零 CPU-GPU 同步；MoE `preprocess_weights` 仅在计时外执行权重重排并无损挂载，确保 `torch.cuda.Event` 端到端计时严格公正。
4. **工具说明**：`tools/rocprof_patch/tblextr.py` 仅修复 DTK 26.04 `rocprof` 后处理中硬编码 `/opt/dtk-26.04/bin/rocminfo` 的路径问题，未修改系统 `/opt` 下任何文件。
5. **存储与持久化**：全部源码、编译产物、测试报告与 Profile 采样均保存在 `/root/private_data/operator-challenge/`，`/tmp` 临时测试文件已彻底清理。
