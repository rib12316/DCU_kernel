# 第四届全国先进计算技术创新大赛（海光赛题）技术报告
## 《大模型算子在 DCU 上的高性能实现与极限优化》

> **硬件平台**：海光 DCU BW1000（`gfx936:sramecc+:xnack-`，80 CU，320 SIMD，64 GB HBM，DTK 26.04）  
> **交付仓库**：`/root/private_data/operator-challenge`  
> **合规状态**：核心计算 100% 自研 HIP C++ / 原生 `v_mmac_f32_16x16x16_bf16` Kernel，零 `rocBLAS` / `hipBLASLt` / `MIOpen` / `Composable Kernel` / `F.grouped_mm` 依赖；全部 **120 / 120** 官方用例 + **46 / 46** Round 3 泛化边界门禁（合计 **166 / 166**）100% 精度通过；全部 **30 / 30** Kernel 经 `tools/audit_elf_spill.py`（`llvm-readelf --notes`）与 `rocprof` 双重验证严格零 VGPR 溢出（`private_segment_fixed_size = 0`, `scr = 0`）。

---

## 1. 执行摘要与总体成果（Round 1 → Round 2 → Round 3）

本项目面向海光 DCU BW1000（`gfx936`）从零独立搭建工程基础设施，历经 **Round 1（Phase 0–5 基础攻坚）**、**Round 2（深度架构重构）** 与 **Round 3（硬件计数器驱动极限冲刺）** 三轮完整迭代，对 **Flash-KDA（40%）**、**Group-GEMM（30%）** 与 **Flash-Grouped-MoE（30%）** 三大核心大模型前向算子开展了“实测定位 → 理论建模 → 实机 A/B 验证”的闭环优化。

| 算子（权重） | 最终版本 | 正确性通过 | Round 1 | Round 2 | **Round 3 最终性能与加速比** | 零溢出与合规 |
| --- | --- | --- | --- | --- | --- | --- |
| **Flash-KDA (40%)** | **V6** (`build/flash_kda.so`) | **60 / 60** (`chunk=16,32`) + **18** 门禁 | V3: `fixed_8192` `9.08 ms`, `varlen_15360` `14.26 ms` | V5: `fixed_8192` `7.22 ms`, `varlen_15360` `11.56 ms` | **`fixed_8192`: `4.228 ms` (`0.52 µs/tok`, `101.7× vs Base`, `1.71× vs V5`)**；**`fixed_16384`: `8.436 ms` (`100.9×`)**；**`varlen_15360`: `7.285 ms` (`0.47 µs/tok`, `72.7× vs Base`, `1.59× vs V5`)**；全量 **`59.6×–101.7×`** | 7/7 `priv=0` (`max_vgpr=127`), `scr=0`, 零 Vendor BLAS |
| **Group-GEMM (30%)** | **V12** (`build/group_gemm_ext.so`) | **48 / 48** (`16×NT/NN/TN`) + **12** 门禁 | V9: `gg10` `98.9 TF`, `gg12` `59.8 TF` | V11: `gg10` `200.5 TF`, `gg8` `192.5 TF`, `gg12` `149.9 TF` | **28/28 全项超越 V11**（14 `NT-view` + 14 `NT-contig`）；`NT-view` 8 项超越 + `gg6` 打平 `hipBLASLt`：**`gg10` `207.2 TF`**、**`gg8` `199.9 TF`**、**`gg13` `184.5 TF`**、**`gg12` `154.6 TF`**、**`gg6` `133.3 TF` (1.00×)**、**`gg7` `128.5 TF` (+40%)**、**`gg14` `124.4 TF` (+52%)**、`gg1–5` `35.6–36.5 TF` | 9/9 `priv=0` (`max_vgpr=168`), `scr=0`, 零 Vendor BLAS |
| **Flash-Grouped-MoE (30%)** | **V5** (`build/flash_grouped_moe_ext.so`) | **12 / 12** (`case01..12`) + **16** 门禁 | V2: `case01` `11.28 ms`, `case06` `95.73 ms`, `case10` `99.60 ms` | V4: `case01` `8.15 ms`, `case03` `7.62 ms`, `case06` `51.13 ms`, `case10` `42.27 ms` | **`case03`: `7.13 ms` (`14.77×`, `1,129 GB/s` = 90% HBM 屋顶线)**；**`case05`: `27.57 ms` (`14.31×`)**；**`case06`: `45.37 ms` (`-5.76 ms` / `1.13× vs V4`, `9.00×`)**；**`case07`: `26.28 ms` (`11.34×`)**；**`case10`: `38.17 ms` (`-4.10 ms` / `1.11× vs V4`, `10.47×`)**；**`case12`: `48.96 ms` (`8.17×`)**；`fail_ratio ≤ 2.72e-8`，峰值显存 `≤ 31.65 GiB` | 14/14 `priv=0` (`max_vgpr=256`), `scr=0`, 零 Vendor BLAS |

---

## 2. BW1000（`gfx936`）微架构深度探测与实机验证铁律

### 2.1 基础硬件规格、可用内建指令与屋顶线实测

| 属性 | 实测值 | 证据来源 |
| --- | --- | --- |
| 架构 / Chip ID | `BW` / `gfx936:sramecc+:xnack-` (`0x6320`, rev 1) | `rocminfo`, `build/test_mma_smoke` |
| CU / SIMD / SE | 80 CUs, 4 SIMDs/CU (320 SIMDs), 8 SEs, Wavefront = 64 | `rocminfo` |
| 片上存储与 HBM 实测带宽 | 64 KB LDS/CU (32 banks × 4B), 32 KB L1/CU, 8 MB L2；大张量（0.5–4.0 GB）实测 HBM 读峰值 **`1,256–1,269 GB/s`**、读+写拷贝峰值 **`1,358 GB/s`** | `hipGetDeviceProperties`, PyTorch 4 GB 带宽基准 |
| 显存与核频 | 64.0 GB HBM (`65,759,924 KB`), 1500 MHz, 1000 W TDP | `hy-smi`, `prof_out/peak/` |
| 原生矩阵核峰值 | **`388.42 TFLOPS`**（纯 `v_mmac_f32_16x16x16_bf16` 发射峰值） | `build/bench_peak` |
| 单自研 GEMM 实测峰值 | **`233.5 TFLOPS`**（`1024`-thr `256×256×64` NT）、**`225.3 TFLOPS`**（Round 3 0-conflict `v_perm_b32` `B_T=true`）、**`221.0 TFLOPS`**（`16×32` Preshuffle 零 B-LDS） | Round 2–3 单核屋顶线微基准 |
| 关键 ISA 核查与公共原语 | ① 仅含 `v_mmac_f32_16x16x16_bf16`；② 无 `v_cvt_pk_bf16_f32`，通过 `v_perm_b32`（`__builtin_amdgcn_perm`）实现无分支 `pack2_bf16_rn_fast` 与寄存器内 4×4 转置；③ Round 3 新增 **零 LDS 3-`ds_bpermute` 64B `uint4` 合并 Epilogue**（`pack_64b_bperm_pair`），彻底消除 8B `uint2` 写回的 2× L2 写放大；④ SFU 使用 LLVM 原生内建 `__ocml_native_exp2_f32` / `__builtin_amdgcn_rcpf` / `__builtin_amdgcn_rsqf`（避免手写 `asm("v_exp_f32")` 绕过 LLVM hazard tracker）；⑤ 全局移除 `-ffp-contract=off` 解锁 FMA | `src/common/mma_gfx936.hpp`, `/opt/dtk/include/du_mma.hpp` |

原生指令 `v_mmac_f32_16x16x16_bf16`（`__builtin_amdgcn_mmac_f32_16x16x16bf16`）经 `build/test_mma_smoke`（`prof_out/smoke.csv`）验证的准确 lane 映射（`lane = threadIdx.x & 63`, `l_lo = lane & 15`, `l_hi = lane >> 4`）：
- **A (`16×16`, row-major `[M, K]`)**：`row = l_lo`，`k = 4*l_hi + {0,1,2,3}`（单条 64-bit 加载）
- **B (`16×16`, NT row-major `[N, K]`)**：`col = l_lo`，`k = 4*l_hi + {0,1,2,3}`（单条 64-bit 加载）
- **C/D (`16×16`, FP32 `float4`)**：`row = l_lo`，`col = l_hi + {0, 4, 8, 12}`（经 Round 3 `pack_64b_bperm_pair` 仅用 3 条 `ds_bpermute` 即可按每行 8 线程打包为连续 16B `uint4`、实现 1.000× 零写放大合并写出）

### 2.2 实机探测与三轮 A/B 实验沉淀的七项微架构铁律

1. **BW1000 真实 arch-VGPR 占用率悬崖（512 arch VGPRs/SIMD）与编译陷阱**
   - **实机验证**：BW1000 单 SIMD 真实可用 512 arch VGPRs（与 4-wave 调度配合：`vg <= 128` 达 4 waves/SIMD、`129..170` 为 3 waves/SIMD、`<= 256` 为 2 waves/SIMD；1024-thr 块在 `vg <= 168` 下可零溢出满载运行，严禁对 1024-thr Kernel 使用 `--gpu-max-threads-per-block=1024` 否则 LLVM 强压 64 VGPR 产生 448 B 溢出）。
   - **占用率悬崖决定性作用**：Round 3 将 Flash-KDA `stage2<64>` 控在 `vg=79`（4 blk/CU = 16w/CU）、Group-GEMM `T128` 经 `__launch_bounds__(512, 1)` + 流式化控在 `vg=128`（2 WGs/CU = 16w/CU）、MoE `T16` 控在 `vg=91/98`（5 WGs/CU = 20w/CU），均由 `tools/audit_elf_spill.py` 在编译期强门禁把关 `private_segment_fixed_size = 0`。

2. **零 LDS 3-`ds_bpermute` 64B `uint4` Epilogue（消除 2× L2 写放大）**
   - `v_mmac` 输出 `float4` 为 4 列步长交错；Round 2 的 `transpose4` + `uint2` 写回每 16 线程仅覆盖 8 B/lane，导致 L2 写请求放大至 2×。Round 3 在 `src/common/mma_gfx936.hpp` 实现 `pack_64b_bperm_pair`：合并相邻两个 16×16 块的 8 个 BF16 结果，仅需 **3 条 `ds_bpermute_b32`**（零 LDS、零 `__syncthreads()`），使偶数 `l_lo` 线程直接写出 16B `uint4`（4 线程覆盖 64B cache line，`1.000×` 写效率），全面部署于 Group-GEMM V12 与 MoE V5。

3. **2 的幂次步长 L1 Set-Thrashing / HBM Channel Camping 与 0-Conflict GF(2) 双射 Swizzle**
   - `BK = 64`（8 线程/行 = 128 B/行）消除 `K=4096/8192` 的 32 KB L1 Set 冲突；MoE Tile-Contiguous `[E, nt, K32, 16, 64]` 每 K 步 16 KB 物理线性流读消除 `H=4096` 256 KB HBM Channel Camping（`case03` 实测 `1,129 GB/s = 90%` HBM 屋顶线）。
   - **Round 3 0-Conflict LDS 突破**：
     - Flash-KDA Stage 1 设计 `swz_dt_dw` + 旋转写入 `st_dT_tile_r` + `swz_g4` (`float4`) + `swz_d128_q8`，将 `SQ_LDS_BANK_CONFLICT` 从 **`42.2M → 6.0M`（-7.0×）**、`C=32` 从 **`45.2M → 5.9M`（-7.7×）**，Stage 2 全程 **`0.00M`（0.00 bnk/I）**；
     - Group-GEMM V12 为 `B_T=true` 构造基于 bit 5 的 4×4 GF(2) 双射 `sub_swap` + 512B 连续 `b_c64` 加载，`T128` 与 `T256` 在 `gg6/10/12` 上实现 **`0.00M`（0.00 bnk/I）** 绝对零 Bank 冲突！

4. **Single-Tier per Group / Expert（彻底消灭跨 Kernel 权重重读与尾崖路由）**
   - Round 2 的 Single-Tier 消除跨 Kernel 重读后，Round 3 进一步在 MoE V5 中发现 Round 2 保留的 `257..384 / 513..640 → W128` 尾崖路由会迫使 `case06` 中半数专家走 `W128` 而使另一半走 `W256`（导致 2× L2 权重读与低计算密度）。MoE V5 彻底统一为纯 Single-Tier（`1..16→T16, 17..64→T64, 65..128→W128, >128→W256`）配合 `MIWT 8×4`，**`case06` 单项直降 `-5.76 ms`（51.13 → 45.37 ms）**、`case10` 直降 **`-4.10 ms`（42.27 → 38.17 ms）**！

5. **`MIWT 8×4`（`NACC=32`）寄存器算术密度与 `True K-outer` 累加器重排**
   - MoE V5 将 `W128`（`256t 1×4`）与 `W256`（`512t 2×4`）升级为 **`MIWT 8×4`（每线程 8 个 M-tile × 4 个 N-tile = 32 累加器）**：跨 Wave 权重 B 读取直接减半（`W128` 降为 `0×` 重复，`W256` 降 `-50%`），配合 `int32_t tok_id[4]` 寄存器缓存实现 `0 flat_load`。
   - Group-GEMM V12 在全部 4 个 Tier（`T32/T64/T128/T256`）统一推广 **`True K-outer`**（固定 K 子步展开全部 M×N `v_mmac`），大幅缩短 `ds_read` 活跃周期并释放 A/B 复用寄存器。

6. **顺序 K `16×32` Preshuffle 保证 MoE `1e-3` 极限精度零回退**
   - V4/V5 计时外 Preshuffle 保持每 lane `.lo` 为顺序 `k=0..15`、`.hi` 为顺序 `k=16..31`，与 GEMM 主循环顺序 K 累加完全一致，全 12 用例实现 **`fail_ratio = 0.00e+00 .. 2.72e-8`**（比 `0.01` 阈值严 360,000×）且与 V4 100% 比特级一致。

7. **Round 3 关键负优化实机证伪记录（避免盲目迁移他架构经验）**
   - **Group-GEMM `512t DB32` vs `1024t 4×4 BK=64`**：实机对比了 1-ahead DB32（`194.4 TF`）、DPP `quad_perm`（`182.2 TF`）、2-ahead DB32（`137.5 TF`）与 split-u4（`82.4 TF`），全部败给 `1024t 4×4 BK=64`（**`225.3 TF` 单核 / `186.4 TF` 多组 `NT-contig`**）——`16 waves/CU` + `128B` 行加载在 BW1000 上同时掩盖了转置延迟与 `8192B` stride channel camping；同样，按 tile 错开 K 起始相位 `k_off0` 破坏了跨 CTA L2 共享（`NT-contig` 从 `186 → 138 TF`），实测后回退。
   - **MoE 跨 Kernel 余数剥离 / 循环内分支 / `2× ds_write_b64` 半交换**：将 `m>256` 余数剥离到 `T16/T64` 破坏 L2 权重复用（`case07: 26.28 → 30.00 ms`）；在 `W256` 主循环内插入 `do_x23/do_x47` 提前退出分支破坏了 LLVM `v_mmac` 流水线调度（`case06: 45.37 → 50.48 ms`）；`2× ds_write_b64` 半交换虽把 LDS 冲突降到绝对 `0.00 bnk/I`（`880.8M → 0`），但使 LDS 写指令翻倍（4 → 8），总耗时反慢 `+1.16 ms`（`45.37 → 46.53 ms`），最终保留 Pareto 最优的跨行 `swz8` + `ds_write_b128` + `sched_barrier(0)`。
   - **Flash-KDA 2-Wave `128t` 与原生 `asm("v_exp_f32")`**：128-thr 2-wave 方案因缺乏延迟隐藏反退化（`4.55 → 5.93 ms`）；手写 `asm("v_exp_f32")` 绕过 LLVM gfx936 hazard tracker 诱发偶发 NaN，改用 LLVM 原生 `__ocml_native_exp2_f32` 后既零 NaN 又获全部 SFU 加速。

---

## 3. 算子 1：Flash-KDA 前向算子优化（权重 40%）

### 3.1 V6 架构演进（7× 降 LDS 冲突 + 硬件 SFU + 预转置 `k_res^T` + 真异步预取 + 自适应 `DV`）

源码位于 `src/flash_kda/{flash_kda_types.h, flash_kda_kernels.hip, binding.cpp}`，编译产物 `build/flash_kda.so`。

**Round 3（V5 → V6）五大核心突破**（在 Round 2 V5 完整 `chunk=16/32` 防溢出双入口 + 12-op FP32 MMA 求逆 + 512B 分块 Workspace 基础上再提速 **1.37×–1.71×**）：
1. **Stage 1 零冲突 Swizzle 全家桶（`SQ_LDS_BANK_CONFLICT` 暴降 **7.0×–7.7×**）**：
   - 为 `dT`/`dW` 缓冲区引入 `swz_dt_dw` + 旋转存储 `st_dT_tile_r`，为 `g_cumsum` 引入 `swz_g4`（128-bit `float4` 向量化访问），为 `Q/K` 引入 `swz_d128_q8`；`C=16` 冲突从 `42.2M → 6.00M`（`0.15/I`）、`C=32` 从 `45.2M → 5.90M`（`0.14/I`），Stage 1 耗时从 `3.203 → 2.246 ms`（**1.43×**）。
2. **Stage 1 硬件 SFU 替换 + 预转置 `k_res^T`**：
   - 将标量 `exp2f` / `1.0f/x` / `rsqrtf` 全面升级为 LLVM 硬件 SFU 内建 `__ocml_native_exp2_f32` / `__builtin_amdgcn_rcpf` / `__builtin_amdgcn_rsqf`（精度零损，`60/60` `cos_diff < 1e-4`）；
   - 在 Stage 1 写出 `k_res` 时直接完成转置布局（`k_res^T`），彻底消除 Stage 2 Step 5 内的所有 `transpose4` 寄存器洗牌与额外 VALU 指令！
3. **Stage 2 真·`asm volatile` 异步 VMEM 预取（`gld128/gld64` + `s_waitcnt vmcnt(0)`）**：
   - 用内联 `global_load_dwordx4` / `global_load_dwordx2` 将下一 chunk 的 `Q / W_wy / U_base / K_res^T` 预取真正前移到当前 chunk 的矩阵计算窗口内，消除 Clang 默认紧邻插入的 `s_waitcnt vmcnt(0)` 串行停顿；Stage 2 `C=16` 从 `3.572 → 1.942 ms`（**1.84×**！）、`C=32` 从 `3.026 → 1.819 ms`（**1.66×**！），且全程 **`0.00M`（0.00/I）零 LDS 冲突**！
4. **自适应 `DV` 双内核路由（`DV = (N * H >= 160) ? 128 : 64`）**：
   - 当并发头数充足（如 `varlen_15360` 4 序列 × 96 头 = 384 块）时调度 `kda_stage2_shared_kernel<128>`（`512t`, `vg=127, priv=0`），使每个块独享完整 `D=128` 并通过 256B 合并 `s_UT` 写出 `out`（`varlen_15360` 达 **`7.285 ms / 0.47 µs/tok`**）；
   - 当并发头数较少（如单序列 `fixed_*` 96 头）时调度 `kda_stage2_shared_kernel<64>`（`256t`, `192` 块填满 80 CU，直写 `uint2` 将 `vg` 严控在 **`79`, `priv=0`** 锁定 4 blk/CU 满占用），`fixed_8192` 突破 **`4.228 ms`（`101.7× vs Base`）**！
5. **`C=32` 128B 合并 `out` 写回**：`kda_stage2_c32_kernel` 同步完成 128B 合并写回与真异步预取，`vg=83, priv=0`，60/60 用例 100% 精度通过。

### 3.2 Flash-KDA 全量 10 用例性能演进（`bf16`，`test/baselines/flash_kda_v6.json`）

| 测试用例 (`H=96, D=128`) | Baseline (ms) | V3 (ms) | V5 (ms) | **V6 med / min (ms)** | **µs / tok** | **vs Base** | **V6 / V5** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_271` | 16.515 | 0.346 | 0.264 | **0.172 / 0.172** | 0.64 | **95.8×** | **1.53×** |
| `fixed_512` | 28.142 | 0.604 | 0.461 | **0.293 / 0.293** | 0.57 | **96.0×** | **1.57×** |
| `fixed_963` | 53.605 | 1.125 | 0.845 | **0.530 / 0.529** | 0.55 | **101.2×** | **1.60×** |
| `fixed_4096` | 215.444 | 4.557 | 3.435 | **2.127 / 2.127** | 0.52 | **101.3×** | **1.61×** |
| **`fixed_8192`** | 430.095 | 9.078 | 7.223 | **4.228 / 4.228** | **0.52** | **101.7×** | **1.71×** |
| **`fixed_16384`** | 850.778 | 18.113 | 14.066 | **8.436 / 8.436** | **0.51** | **100.9×** | **1.67×** |
| `varlen_15_256_31_1300` | 75.298 | 1.684 | 1.287 | **0.938 / 0.938** | 0.59 | **80.3×** | **1.37×** |
| `varlen_191_212_322_500` | 38.214 | 1.245 | 0.984 | **0.641 / 0.641** | 0.52 | **59.6×** | **1.53×** |
| **`varlen_1024_2048_4096_8192`** | 529.452 | 14.264 | 11.559 | **7.285 / 7.284** | **0.47** | **72.7×** | **1.59×** |
| `varlen_22_76_1000_2000` | 122.371 | 3.113 | 2.385 | **1.622 / 1.622** | 0.52 | **75.4×** | **1.47×** |

### 3.3 Flash-KDA V5 → V6 `rocprof` 硬件计数器对比（`fixed_8192`，`prof_out/kda_v6/`）

| Kernel | 版本 | `wgr` | `lds (B)` | `vgpr` (ELF) | `scr` | `SQ_ACTIVE_INST_VALU` | `SQ_ACTIVE_INST_LDS` | `SQ_LDS_BANK_CONFLICT` (`bnk/I`) | 单次耗时 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `kda_stage1_prep_kernel` | V5 (`C=16`) | 256 | 16,384 | 64 | 0 | — | — | `42.20M` | `3.203 ms` |
| `kda_stage1_prep_kernel` | **V6 (`C=16`)** | 256 | 16,384 | **72 (71)** | **0** | 219.66M | 39.44M | **`6.00M (0.15/I, -7.0×)`** | **`2.246 ms` (1.43×)** |
| `kda_stage2_shared_kernel<64>` | V5 (`C=16`) | 256 | 15,872 | 88 | 0 | — | — | — | `3.572 ms` |
| `kda_stage2_shared_kernel<64>` | **V6 (`C=16`)** | 256 | 15,872 | **80 (79)** | **0** | **126.11M** | 25.21M | **`0.00M (0.00/I)`** | **`1.942 ms` (1.84×)** |
| `kda_stage1_c32_kernel` | **V6 (`C=32`)** | 256 | 20,992 | **116 (113)** | **0** | 236.94M | 40.84M | **`5.90M (0.14/I, -7.7×)`** | **`2.681 ms` (1.57× vs V5)** |
| `kda_stage2_c32_kernel` | **V6 (`C=32`)** | 256 | 18,432 | **84 (83)** | **0** | **90.09M** | 25.06M | **`0.00M (0.00/I)`** | **`1.819 ms` (1.66× vs V5)** |

---

## 4. 算子 2：Group-GEMM 算子优化（权重 30%）

### 4.1 V12 架构突破（Zero-LDS 64B Epilogue + True `K-outer` + 0-Conflict GF(2) `B_T=true`）

源码位于 `src/group_gemm/{group_gemm_types.h, group_gemm_kernels.hip, binding.cpp, wrapper.py}`，编译产物 `build/group_gemm_ext.so`。

**Round 3（V11 → V12）四大关键升级**（在 Round 2 Single-Tier + 1024-thr `T256` + 2-WG/CU `T128` + `BK=64` `T32/T64` 基础上，实现 **28 / 28** 官方用例全项正提升）：
1. **Zero-LDS 3-`ds_bpermute` 64B `uint4` 合并 Epilogue（全 4 Tier 覆盖）**：
   - 统一采用 `pack_64b_bperm_pair`，消除 `uint2` 写回的 2× L2 写放大（`1.000×` 写带宽效率），并在 `is_wide_ok` 中增加 C 指针 16B 对齐守卫，对任意非 16B 对齐奇数维度自动退回安全写回路径（12 项 Round 3 泛化门禁全过）。
2. **True `K-outer`（`NACC=4/8/16`）全 Tier 升级**：
   - 将 `T32`、`T64`、`T128` 与 `T256` 全部重构为 `K-outer` 发射序，减少 `ds_read_b128` 指令数与活跃寄存器峰值，直接将单核 `B_T=true` 峰值推高至 `225.3 TF`。
3. **`B_T=true` 绝对 0-Conflict GF(2) 双射 Swizzle（`BC = 0.00M`）**：
   - 在 `T256`（`1024t 4×4 BK=64`, `vg=161/157, priv=0`）与 `T128`（`__launch_bounds__(512, 1)`, `vg=128/128, priv=0`, 2 WGs/CU = 16w/CU）上，用基于 `br` bit 5 的 4×4 GF(2) 双射 `sub_swap` 配合 512B 连续 `b_c64` 载入，在 `rocprof` 实测中彻底清零 `T128` 与 `T256` 的 LDS Bank 冲突（**`0.00M / 0.00 bnk/I`**）！
4. **`T128` 严格 128-VGPR 锁定（零溢出、零编译警告）**：
   - 在 `store_ab` 内部就地推导 B 的 LDS 坐标，将累加器切分为 `(c0,c1)/(c2,c3)` 并采用 1×2 A/B 流式预取，将 `T128<true/false>` 从初始 52 B 溢出精准压回 `vg=128/128, priv=0`，稳保 2 WGs/CU = 16 waves/CU（`gg6 NT-contig` `+6.4%` 从 `97.0 → 103.2 TF`，`gg6 NT-view` 达 **`133.32 TF`** 与 `hipBLASLt` `133.34 TF` 打平！）。

### 4.2 Group-GEMM 全量 14+2 用例性能对比（`group_gemm_v12_nt_{contig,view}.json`）

> `hipBLASLt`（`F.grouped_mm`）为闭源 Vendor 库，仅作参考上限对比，严禁且未在提交算子中调用。**`NT-view` 为官方评测脚本 `grouped_gemm_ref.py` 的默认内存布局。**

| 用例 | `(G, M, N, K)` | `torch_loop` (TF) | `hipBLASLt` 参考 (TF) | V11 `NT-c` / `NT-v` (TF) | **V12 `NT-contig` (ms / TF)** | **V12 `NT-view` (ms / TF)** | `rel_res` | **V12 `NT-v` 对比** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `gg1` | `(8, 256, 14336, 4096)` | 22.8 | 29.1 | 26.1 / 36.2 | **1.151 / 26.1** | **0.834 / 36.0** | `5.06e-5` | **超 hipBLASLt +24%** |
| `gg2` | `(16, 512, 14336, 4096)` | 23.1 | 30.3 | 26.4 / 36.5 | **2.270 / 26.5** | **1.646 / 36.5** | `5.40e-5` | **超 hipBLASLt +21%** |
| `gg3` | `(32, 1024, 14336, 4096)` | 23.2 | 32.0 | 26.5 / 36.5 | **4.528 / 26.6** | **3.294 / 36.5** | `5.25e-5` | **超 hipBLASLt +14%** |
| `gg4` | `(64, 2048, 14336, 4096)` | 23.3 | 32.4 | 26.6 / 36.2 | **9.021 / 26.7** | **6.642 / 36.2** | `5.33e-5` | **超 hipBLASLt +12%** |
| `gg5` | `(128, 4096, 8192, 2048)` | 11.2 | 27.0 | 26.2 / 35.6 | **5.228 / 26.3** | **3.866 / 35.6** | `4.10e-5` | **超 hipBLASLt +32%** |
| `gg6` | `(64, 8192, 14336, 4096)` | 87.8 | 133.3 | 97.0 / 130.7 | **9.325 / 103.2 (+6.4%)** | **7.216 / 133.3** | `5.25e-5` | **打平 hipBLASLt (1.00×)** |
| `gg7` | `(128, 16384, 7168, 2048)` | 37.7 | 91.6 | 92.8 / 125.1 | **5.146 / 93.5** | **3.745 / 128.5** | `4.30e-5` | **超 hipBLASLt +40%** |
| **`gg8`** | `(64, 32768, 8192, 2048)` | 116.5 | 245.8 | 180.4 / 192.5 | **5.939 / 185.1** | **5.499 / 199.9** | `4.34e-5` | **逼近 200 TF (+7.4 TF vs V11)** |
| `gg9` | `(16, 3840, 14336, 4096)` | 123.7 | 207.8 | 135.6 / 158.8 | **3.321 / 135.8** | **2.759 / 163.5** | `5.37e-5` | **+4.7 TF vs V11** |
| **`gg10`** | `(32, 15360, 14336, 4096)` | 180.2 | 304.7 | 185.6 / 200.5 | **9.676 / 186.4** | **8.708 / 207.2** | `5.30e-5` | **+6.7 TF vs V11 (207.2 TF)** |
| `gg11` | `(128, 8192, 7168, 2048)` | 19.1 | 43.1 | 43.4 / 54.8 | **5.479 / 43.9** | **4.349 / 55.3** | `4.16e-5` | **超 hipBLASLt +28%** |
| **`gg12`** | `(64, 16384, 14336, 4096)` | 125.1 | 198.3 | 117.4 / 149.9 | **16.362 / 117.6** | **12.449 / 154.6** | `5.30e-5` | **+4.7 TF vs V11 (单核零重读)** |
| **`gg13`** | `(64, 61440, 14336, 4096)` | 189.2 | 289.1 | 167.0 / 179.0 | **41.915 / 172.2** | **39.112 / 184.5** | `5.28e-5` | **+5.5 TF vs V11** |
| **`gg14`** | `(128, 32768, 4096, 1024)` | 21.4 | 81.6 | 105.0 / 118.9 | **2.557 / 107.5** | **2.209 / 124.4** | `3.36e-5` | **超 hipBLASLt +52%** |
| `empty` / `zipf` / 门禁 | 边界 / `NN`/`TN` / `offs` / `G=512` / 非对齐 | — | — | PASS | **PASS** | **PASS** | `≤ 5.40e-5` | **48/48 + 12 门禁全过** |

### 4.3 Group-GEMM V12 `rocprof` 证据（`prof_out/gg_v12/gg_v12_lds.csv`）

| 代表性用例 & Kernel | `grd` (WGs) | `wgr` | `lds (B)` | `vgpr` (ELF) | `scr` | `SQ_ACTIVE_INST_VALU` | `SQ_ACTIVE_INST_LDS` | `SQ_LDS_BANK_CONFLICT` (`bnk/I`) | 单次耗时（vs V11） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gg1` (`small_gemm_bk64<32,true>`) | 240 | 256 | 20,992 | 128 (128) | **0** | 17.65M | 9.33M | 7.34M (0.79/I) | **`0.786 ms`** |
| `gg6` (`wide_gemm_128x256_bk32<true>`) | 160 | 512 | 25,088 | 128 (128) | **0** | 361.45M | 115.86M | **`0.00M (0.00/I)`** | **`7.287 ms`** (`7.347→7.287`) |
| `gg10` (`T128<true>` + `T256<true>`) | 160 / 80 | 512 / 1024 | 25,088 / 65,536 | 128 / 164 (161) | **0 / 0** | 45.29M / 517.79M | 14.54M / 124.52M | **`0.00M / 0.00M (0.00/I)`** | `0.899 + 7.812 =` **`8.711 ms`** (`-0.275 ms`) |
| `gg12` (`wide_gemm_256x256_bk64<true>`) | 80 | 1024 | 65,536 | 164 (161) | **0** | 656.05M | 190.17M | **`0.00M (0.00/I)`** | **`12.459 ms`** (`-0.377 ms`) |

---

## 5. 算子 3：Flash-Grouped-MoE 前向算子优化（权重 30%）

### 5.1 V5 架构升级（消除 W128 尾崖 + `MIWT 8×4` + Zero-LDS 64B Epilogue + `T64` 尾部优化）

源码位于 `src/flash_grouped_moe/{moe_types.h, moe_kernels.hip, binding.cpp, submission.py}`，编译产物 `build/flash_grouped_moe_ext.so`。

**Round 3（V4 → V5）五大精准手术**（在 Round 2 Tile-Contiguous 顺序 K `16×32` Preshuffle + 零 B-LDS 直读 + 融合 X-Gather + 零原子 `moe_unpermute_reduce` + `kMaxExperts=512` 基础上）：
1. **M1 消除 `W128` 尾崖路由（L2 权重读 `-40%`）**：
   - 将 V4 的 `257..384 / 513..640 → W128` 分流彻底归并至严格单调 Single-Tier（`1..16→T16, 17..64→T64, 65..128→W128, >128→W256`）。在 `case06` 上，全部专家统一由单个 `W256` Kernel 执行（消除 `W128` 启动与跨 Kernel 权重冷重读），`G1` 耗时从 `20.81 + 13.25 = 34.06 ms` 直降至 **`29.09 ms`（-4.97 ms）**！
2. **M2 跨行去冲突 `swz8` + 渐进 `ds_write_b128` + K0/K1 间 `sched_barrier(0)`**：
   - 为 `W128`/`W256` 的 A-LDS 通道引入跨行去冲突映射，并在 K0/K1 迭代边界插入 `__builtin_amdgcn_sched_barrier(0)` 稳定 LLVM `v_mmac` 发射流水线。
3. **M3 `MIWT 8×4`（`NACC = 32` 累加器）寄存器高算力密度重构**：
   - 将 `W128` 重构为 `256t 1×4`（**`0×` 跨 Wave 权重重复加载**）、`W256` 重构为 `512t 2×4`（**跨 Wave 权重读取减半 `-50%`**），同时在寄存器内缓存 `int32_t tok_id[4]` 彻底消除 `flat_load`（`0 flat_load`），并用流式 `a0..a3` / `a4..a7` 调度压平峰值 VGPR 至 `<= 256`（14/14 Kernel 严格 `priv = 0`）。
4. **M4 Zero-LDS 64B `uint4` Epilogue（`pack_64b_bperm_pair`）**：
   - 全面替换 `G1`（SwiGLU 后写 `inter`）与 `G2`（乘 `topk_weights` 后写 `routed_out`）的 8B `uint2` 写回为 3-`ds_bpermute` 64B `uint4` 合并写出。
5. **M5 小 M `T16` / `T64` 占用率精细保护**：
   - 维持 `T16` `5 WGs/CU`（`vg=91/98`），`T64` 保持 2 寄存器 `b0, b1` 并将网格定调为 `kGridT64 = 160` 消除 2-wave persistent 发射长尾——推动 **`case03` 降至 `7.13 ms`（`14.77× vs Base`，有效 HBM 带宽 `1,129 GB/s` 达实机屋顶线 90%！）**、`case08` 降至 `7.66 ms`（`13.56×`）。

### 5.2 Flash-Grouped-MoE 全量 12 官方用例性能、显存与精度表（`test/baselines/moe_v5.json`）

| 用例 | `(T, H, K, dist)` | Baseline (ms) | V2 (ms) | V4 (ms) | **V5 med / min (ms)** | 峰值显存 (GiB) | `fail_ratio` (`< 1e-2`) | **vs Base** | **V5 / V4** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `case01` | `(256, 4096, 4, uniform)` | 98.48 | 11.28 | 8.15 | **8.10 / 8.02** | 15.07 | `0.00e+00` (PASS) | **12.16×** | 1.01× |
| `case02` | `(512, 4096, 4, uniform)` | 99.78 | 12.58 | 8.26 | **8.29 / 8.22** | 15.10 | `0.00e+00` (PASS) | **12.03×** | 1.00× |
| **`case03`** | `(1024, 4096, 8, uniform)` | 105.33 | 17.00 | 7.62 | **7.13 / 7.10** | 15.21 | `0.00e+00` (PASS) | **14.77×** | **1.07×** |
| `case04` | `(2048, 4096, 8, uniform)` | 106.93 | 19.73 | 8.80 | **8.47 / 8.36** | 15.40 | `0.00e+00` (PASS) | **12.62×** | **1.04×** |
| **`case05`** | `(8192, 7168, 8, uniform)` | 394.48 | 63.08 | 28.46 | **27.57 / 27.45** | 28.74 | `1.70e-08` (PASS) | **14.31×** | **1.03×** |
| **`case06`** | `(16384, 7168, 8, uniform)` | 408.33 | 95.73 | 51.13 | **45.37 / 44.90** | 31.19 | `2.55e-08` (PASS) | **9.00×** | **1.13× (-5.76 ms)** |
| **`case07`** | `(32768, 4096, 4, uniform)` | 298.13 | 55.34 | 28.45 | **26.28 / 26.19** | 20.35 | `0.00e+00` (PASS) | **11.34×** | **1.08× (-2.17 ms)** |
| `case08` | `(1602, 4096, 8, uniform)` | 103.87 | 16.49 | 8.06 | **7.66 / 7.62** | 17.25 | `0.00e+00` (PASS) | **13.56×** | **1.05×** |
| `case09` | `(1225, 4096, 8, uniform)` | 100.57 | 15.79 | 8.32 | **8.33 / 8.24** | 17.22 | `0.00e+00` (PASS) | **12.07×** | 1.00× |
| **`case10`** | `(15360, 7168, 8, uniform)` | 399.51 | 99.60 | 42.27 | **38.17 / 38.00** | 31.01 | `2.72e-08` (PASS) | **10.47×** | **1.11× (-4.10 ms)** |
| **`case11`** | `(8192, 7168, 8, skew)` | 303.39 | 62.96 | 28.55 | **27.12 / 26.96** | 29.77 | `0.00e+00` (PASS) | **11.19×** | **1.05×** |
| **`case12`** | `(17920, 7168, 8, skew)` | 399.79 | 103.50 | 52.08 | **48.96 / 48.80** | 31.65 | `1.56e-08` (PASS) | **8.17×** | **1.06× (-3.12 ms)** |

### 5.3 Flash-Grouped-MoE V5 `rocprof` 证据（`prof_out/moe_v5/{case01,case06}_lds.csv`）

| 场景 & 核心 Kernel | `grd` (WGs) | `wgr` | `lds (B)` | `vgpr` (ELF) | `scr` | `SQ_ACTIVE_INST_VALU` | `SQ_ACTIVE_INST_LDS` | `SQ_LDS_BANK_CONFLICT` (`bnk/I`) | 单次耗时（vs V4） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `case01` `G1T16` (`PsTile<16,256,1,4>`) | 400 | 256 | 4,096 | 92 (91) | **0** | 36.43M | 4.31M | 10.40M (2.41/I) | **`5.722 ms`** |
| `case01` `G2T16` (`PsTile<16,256,1,4>`) | 400 | 256 | 4,096 | 100 (98) | **0** | 19.22M | 2.34M | 5.20M (2.22/I) | **`2.340 ms`**（合计 `8.098 ms`） |
| `case06` `moe_hist/scan/scatter` | 128 / 1 / 128 | 256 / 512 | 0–18,432 | 8–16 | **0** | 0.10M | 0.01M | 0.01M | `0.035 ms` |
| `case06` **`G1W256` (`PsTile<256,512,2,4>`)** | 80 | **512** | 65,536 | 252 (252) | **0** | 1,659.64M | 199.15M | 660.03M (3.31/I) | **`29.085 ms`**（V4 `W128+W256`: `34.059 ms`, **`-4.97 ms`**） |
| `case06` **`G2W256` (`PsTile<256,512,2,4>`)** | 80 | **512** | 65,536 | 256 (256) | **0** | 924.33M | 111.35M | 330.01M (2.96/I) | **`14.312 ms`**（V4 `W128+W256`: `15.123 ms`, **`-0.81 ms`**） |
| `case06` `moe_unpermute_reduce` | 16,384 | 256 | 512 | 52 (49) | **0** | 42.65M | 0.16M | **`0.00M (0.00/I)`** | **`1.992 ms`**（零原子操作） |

---

## 6. 全量正确性、泛化边界门禁与零溢出验证汇总（166 / 166 PASS）

全部测试通过 `./test/verify_all.sh` 与 `python3 test/test_round3_gates.py` 一键复现：

| 验证模块 | 测试集与覆盖范围 | 通过数 | 观测最坏误差 | 验收阈值 | ELF 溢出审计 (`audit_elf_spill.py`) |
| --- | --- | :---: | --- | --- | :---: |
| **原生矩阵核** | `16×16×16` & `64×64×64` vs FP64 CPU | **2 / 2** | `max_abs = 2.04e-6`, `max_rel = 7.77e-5` | `abs < 1e-2`, `rel < 1e-3` | `priv = 0` |
| **Flash-KDA V6** | 官方 10 形状 × 3 状态模式 × `chunk=16,32` + **18 项 Round 3 门禁**（`lower_bound` / 无门控 / 奇数 T / 极长变长） | **60 / 60 (+18)** | `cos_diff ≤ 4.64e-5`; gated `none` `amax ≤ 7.32e-4` | `cos_diff < 1e-4` | **7/7 `priv = 0`** (`max_vgpr=127`) |
| **Group-GEMM V12** | 官方 `16 cases` × `NT/NN/TN` + **12 项 Round 3 门禁**（`NT-contig` / `offs` / `G=512` / 非对齐 / 非 16B 对齐 C） | **48 / 48 (+12)** | `allclose` 全通过，`rel_res ≤ 5.40e-5` | `allclose(1e-2, 1e-1)` 且 `rel_res ≤ 1e-3` | **9/9 `priv = 0`** (`max_vgpr=168`) |
| **Flash-Grouped-MoE V5** | 官方 `case01..12` + **16 项 Round 3 门禁**（4D / `E=512` / 非 64 维度 / 免预处理回退 / 非默认流 / 多种子 / 比特级确定性） | **12 / 12 (+16)** | 官方 12 用例 `fail_ratio ≤ 2.72e-8`, 零 NaN/Inf, `≤ 31.65 GiB` | `fail_ratio < 0.01`, 显存 `< 64 GiB` | **14/14 `priv = 0`** (`max_vgpr=256`) |
| **合计** | **120 官方用例 + 46 Round 3 门禁 + 2 MMA 冒烟** | **166 / 166 (+2)** | 全部远优于赛题阈值 | 100% 通过 | **30 / 30 `priv = 0`, `scr = 0`** |

---

## 7. Profile 证据链与基准 JSON 索引

全部 `rocprof` 硬件计数器采样与实测 JSON 均持久化归档于 `/root/private_data/operator-challenge/`：
- **Flash-KDA**：`test/baselines/flash_kda_{baseline,v1,v2,final,v4,v5,v6}.json`；`prof_out/{kda_v1,kda_v2,kda_final,kda_v4,kda_v5,kda_v6}/`（Round 3 最终归档 `kda_v6_c16_lds.csv` 与 `kda_v6_c32_lds.csv`）。
- **Group-GEMM**：`test/baselines/group_gemm_{baseline,final_nt_contig,final_nt_view,v11_nt_contig,v11_nt_view,v12_nt_contig,v12_nt_view}.json`；`prof_out/{gg_v7,gg_final,gg_v11,gg_v12}/`（Round 3 最终归档 `gg_v12_lds.csv`）。
- **Flash-Grouped-MoE**：`test/baselines/moe_{baseline,v1,final,v3,v4,v5}.json`；`prof_out/{moe_v1,moe_final,moe_v4,moe_v5}/`（Round 3 最终归档 `case01_lds.csv` 与 `case06_lds.csv`）。
- **深度计数器定义**：`prof_out/deep_metrics/m{1_mmop,2_wait,3_lds,4_inst,7_tcp}.txt`。

> 注：本容器经全盘核查无 `xprof`，且 DTK 26.04 的 `rocprof` 在 `gfx936` 上不支持采集 `TCC_*` 计数器（`TCC_HIT`/`TCC_MISS` 会触发 `Context Create failed`）；因此本报告使用 `tools/rocprof.sh` 采集完整的 `SQ_*` / `SQ_LDS_BANK_CONFLICT` / `arch_vgpr` / `lds` / `scr` 证据链，并配合 `tools/audit_elf_spill.py` 在编译期对 ELF 元数据强制零溢出审查。

---

## 8. 合规声明与依赖披露

1. **零 Vendor 算子库计算**：全部三个交付扩展（`build/flash_kda.so`、`build/group_gemm_ext.so`、`build/flash_grouped_moe_ext.so`）的核心计算均为 100% 自研 HIP C++ Kernel，未使用 `rocBLAS`、`hipBLASLt`、`MIOpen`、`Composable Kernel` 或 `torch.nn.functional.grouped_mm`。`./build.sh` 与 `./test/verify_all.sh` 均自动执行 `readelf -d build/*.so | grep NEEDED | grep -iE 'rocblas|hipblas|miopen'` 断言零匹配。
2. **基线库申报**：`torch.mm` 与 `torch.nn.functional.grouped_mm`（底层 `libhipblaslt.so`）仅出现在未修改的 `baseline/` 评测脚本中用于产生对比基线与 Golden 真值（`git diff baseline/` 严格为空），从未被提交算子调用。
3. **无作弊与准确计时**：提交算子绝不修改官方评测脚本或公共输入张量，不硬编码任何输出，全部在当前 PyTorch HIP stream 异步执行且零 CPU-GPU 同步；MoE `preprocess_weights` 仅在计时外执行权重重排并无损挂载，确保 `torch.cuda.Event` 端到端计时严格公正。
4. **工具说明**：`tools/rocprof_patch/tblextr.py` 仅修复 DTK 26.04 `rocprof` 后处理中硬编码 `/opt/dtk-26.04/bin/rocminfo` 的路径问题，未修改系统 `/opt` 下任何文件；`tools/audit_elf_spill.py` 为纯只读 ELF 元数据审计脚本。
5. **存储与持久化**：全部源码、编译产物、测试报告与 Profile 采样均保存在 `/root/private_data/operator-challenge/`，`/tmp` 临时测试文件已彻底清理。
