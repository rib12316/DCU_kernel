# 第四届全国先进计算技术创新大赛（海光赛题）—— 大模型算子在 DCU 上的高性能实现与优化

本仓库包含面向 **海光 DCU BW1000 (`gfx936`)** 从零自研的三大核心前向算子 HIP C++ 高性能实现、全量正确性校验套件、`rocprof` 微架构分析证据链与完整技术报告（[report.md](report.md)）。

**合规承诺**：全部三大提交算子的核心计算均为 **100% 自研 HIP C++ / `v_mmac_f32_16x16x16_bf16` 矩阵核心 Kernel**，**严禁且未链接/调用任何 `rocBLAS`、`hipBLASLt`、`MIOpen` 或 `torch.nn.functional.grouped_mm`**（每次 `./build.sh` 自动执行 `readelf -d` 零依赖校验；全部 **30 / 30** 个 Kernel 经 `llvm-readelf --notes` 与 `rocprof` 双重验证 `private_segment_fixed_size = 0, scr = 0`）。

---

## 1. 实测硬件与软件栈规格（BW1000 / `gfx936`）

| 项目 | 实测值 | 来源 / 证据 |
| --- | --- | --- |
| 设备架构 / Target | `BW`, `gfx936:sramecc+:xnack-` (`--offload-arch=gfx936`) | `rocminfo`, `hipGetDeviceProperties` |
| 计算单元 / 阵核 | 80 CUs (4 SIMDs/CU, 8 SEs), Wavefront = 64 | `rocminfo` |
| 实测扩展 VGPR 文件与占用悬崖 | 实测 `512` arch VGPRs/SIMD 占用悬崖（`vg <= 128` 满载 4 waves/SIMD，`129..170` 降为 3 waves/SIMD，`<= 256` 2 waves/SIMD）；1024-thr 宽核可在 `161` VGPRs 下零溢出满载运行 | `tools/audit_elf_spill.py`, `prof_out/gg_v12/`, `prof_out/moe_v5/` |
| 片上存储与 HBM 带宽 | 64 KB LDS / CU, 32 KB L1 / CU, 8 MB L2；实测大张量 HBM 读峰值 **`1,256 GB/s`**、拷贝 **`1,358 GB/s`** | `hipGetDeviceProperties`, PyTorch 4 GB 带宽实测 |
| 显存与频率 | 64.0 GB HBM (`65,759,924 KB`), 1500 MHz (`GRBM` 实测 ~1.5 GHz), 1000 W TDP | `hy-smi`, `prof_out/peak/` |
| 实测矩阵核峰值 | **`388.42 TFLOPS`** 纯 `v_mmac_f32_16x16x16_bf16` 峰值；单自研 GEMM 达 **`234.6 TF` (NT DB32) / `225.3 TF` (BT 1024t K-outer) / `221.0 TF` (16×32 Preshuffle)** | `build/bench_peak`, Round 2/3 微基准 |
| 软件环境 | DTK 26.04 (`/opt/dtk`), PyTorch 2.11.0 (HIP 6.3), Python 3.10, GCC/Ninja | `hipcc --version`, `torch.__version__` |

---

## 2. 成果总览（120 / 120 官方 + 46 / 46 Round 3 门禁通过 + 30 / 30 零 VGPR Spill + 零 Vendor BLAS）

| 算子（线上权重） | 最终版本 | 正确性通过率 | 关键精度指标 | 关键性能与加速比（Round 3） | Profile 证据 |
| --- | --- | --- | --- | --- | --- |
| **Flash-KDA (40%)** | **V6** (`build/flash_kda.so`) | **60 / 60 (100%)** (`chunk=16 & 32`) + 18 边界门禁 | `cos_diff ≤ 4.64e-5` (`< 1e-4`), gated `none` `amax ≤ 7.32e-4` | `fixed_8192`: **4.228 ms (`0.52 µs/tok`, 101.7× vs Base, 1.71× vs V5)**; `fixed_16384`: **8.436 ms (`0.51 µs/tok`, 100.9×)**; `varlen_15360`: **7.285 ms (`0.47 µs/tok`, 72.7×, 1.59× vs V5)**; 全量 **59.6×–101.7×** | `prof_out/kda_v6/` |
| **Group-GEMM (30%)** | **V12** (`build/group_gemm_ext.so`) | **48 / 48 (100%)** (`16 cases × NT/NN/TN`) + 12 边界/contig/`offs` 门禁 | `allclose` 全过, `rel_res ≤ 5.40e-5` (`≤ 1e-3`) | `NT-view` 官方布局 **8/14 超越 + `gg6` 追平 `hipBLASLt`（14/14 全面超越 V11）**：`gg10` **207.2 TF**、`gg8` **199.9 TF**、`gg13` **184.5 TF**、`gg12` **154.6 TF**、`gg6` **133.3 TF**、`gg14` **124.4 TF (+52% 超 hipBLASLt)**；`NT-contig` 14/14 全超 V11（`gg10` **186.4 TF**, `gg6` **103.2 TF**） | `prof_out/gg_v12/` |
| **Flash-Grouped-MoE (30%)** | **V5** (`build/flash_grouped_moe_ext.so`) | **12 / 12 (100%)** (`case01..12`) + 16 多 Seed/边界/逐位门禁 | `fail_ratio = 0.00e+00 .. 2.72e-8` (`< 0.01`, 与 V4 逐位一致), 零 NaN/Inf | `case01`: **8.10 ms (12.2×)**; `case03`: **7.13 ms (14.8×, 达 90% HBM 屋顶线)**; `case05`: **27.57 ms (14.3×)**; `case06`: **45.37 ms (9.0×, -5.76 ms vs V4)**; `case07`: **26.28 ms (11.3×)**; `case10`: **38.17 ms (10.5×, -4.10 ms vs V4)**; `case12`: **48.96 ms (8.2×, -3.12 ms vs V4)**; 峰值显存 `≤ 31.65 GiB` | `prof_out/moe_v5/` |

---

## 3. 代码仓库结构

```text
DCU_kernel/
├── README.md                         # 本文件：环境规格、一键构建与复现命令
├── report.md                         # 完整技术报告：微架构发现、Round 1/2 演进、全量对比表、rocprof 证据链与合规声明
├── build.sh                          # 一键编译脚本（CMake 测试 + 3 个 PyTorch 扩展 + ELF 零 Vendor 库审计）
├── CMakeLists.txt                    # 自动探测 DTK/HIP 与 gfx936，构建独立 HIP 烟雾/屋顶线程序
├── include/
│   └── ops.h                         # 三大算子统一 C++/HIP 启动头文件
├── src/
│   ├── common/
│   │   └── mma_gfx936.hpp            # 原生 v_mmac_f32_16x16x16_bf16 封装、无分支 v_perm_b32 BF16 打包与零 LDS 64B uint4 Epilogue
│   ├── flash_kda/                    # Flash-KDA V6（chunk=16/32 防溢出双入口、7×降冲突 Swizzle、真异步 VMEM 预取、K2 预置换免转置、自适应 DV=64/128）
│   ├── group_gemm/                   # Group-GEMM V12（Single-Tier 零重读、True K-outer NACC=16、0-conflict GF(2) B_T=true、64B uint4 Epilogue、vg<=128 T128）
│   └── flash_grouped_moe/            # Flash-Grouped-MoE V5（16×32 Tile-Contiguous 顺序K Preshuffle、MIWT 8×4 W128/W256、零 LDS 64B uint4 Epilogue、E≤512）
├── test/
│   ├── verify_all.sh                 # 一键合规审计 + 零溢出审计 + 三大算子 120 官方用例回归脚本（支持 --quick）
│   ├── test_round3_gates.py          # 46 项 Round 3 专项门禁（lower_bound / NT-contig / offs / 多 Seed / 4D / E=512 / 非对齐）
│   ├── test_mma_smoke.hip            # gfx936 原生矩阵核 lane 映射烟雾测试
│   ├── bench_peak.hip                # BW1000 算力/带宽屋顶线微基准
│   ├── run_baselines.py              # 基线复现脚本
│   └── baselines/                    # 全量基线与各版本迭代 JSON 评测结果（含 flash_kda_v6, group_gemm_v12, moe_v5）
├── baseline/                         # 参考评测与 Golden 校验脚本（未修改任何官方评测代码）
├── tools/
│   ├── audit_elf_spill.py            # 编译期 AMDGPU ELF 元数据零 VGPR 溢出自动门禁（private_segment_fixed_size == 0）
│   ├── rocprof.sh                    # DTK 26.04 rocprof 包装脚本（修复 /opt/dtk-26.04/bin/rocminfo 硬编码路径）
│   └── rocprof_patch/                # 仅修改 rocminfo PATH 解析的 tblextr.py 副本
└── prof_out/                         # 归档的 rocprof 硬件计数器 CSV 与统计表（kda_v6, gg_v12, moe_v5 等）
```

---

## 4. 一键编译与合规检查

```bash
# 克隆仓库并进入项目根目录
git clone git@github.com:rib12316/DCU_kernel.git
cd DCU_kernel

# 一键编译全部 C++ 测试工具 + 3 个算子扩展，并自动执行 ELF 零 Vendor BLAS 校验
./build.sh

# 彻底清理 build/ 并从零重建
./build.sh reconfigure

# 一键运行三大算子合规审计、零溢出审计与 120 官方用例正确性验证（--quick 快速回归，无参数全量验证）
./test/verify_all.sh --quick
./test/verify_all.sh
# 运行 46 项 Round 3 边界/抗偏移/多 Seed 专项门禁
python3 test/test_round3_gates.py
```

编译产物（均位于 `build/`，绝不写入系统盘 `/`）：
- `build/test_mma_smoke`、`build/bench_peak`
- `build/flash_kda.so`
- `build/group_gemm_ext.so`
- `build/flash_grouped_moe_ext.so`

手动复核 ELF 动态链接依赖：
```bash
for so in build/flash_kda.so build/group_gemm_ext.so build/flash_grouped_moe_ext.so; do
  echo "=== $so ==="
  readelf -d "$so" | grep NEEDED
done
```

---

## 5. 全量正确性与性能复现命令

### 5.1 Flash-KDA V6（40%）
```bash
# 全量 60 用例正确性验证（chunk=16 与 chunk=32 × 10 形状 × 3 状态模式）
python3 baseline/FlashKDA/test_fwd.py --impl custom --module-path build/flash_kda.so --chunks 16,32 --no-cache

# 官方 10 用例性能评测
python3 baseline/FlashKDA/benchmark.py --impl custom --module-path build/flash_kda.so \
  --report-json test/baselines/flash_kda_v6.json
```

### 5.2 Group-GEMM V12（30%）
```bash
# 全量 48 用例（16 用例 × NT/NN/TN）正确性验证
python3 baseline/GroupGemm/grouped_gemm_ref.py --impl custom \
  --custom-module src/group_gemm/wrapper.py --cases all --layouts NT,NN,TN --check-only

# NT-view 官方布局全量性能评测
python3 baseline/GroupGemm/grouped_gemm_ref.py --impl custom,vendor \
  --custom-module src/group_gemm/wrapper.py --layouts NT --cases gg1,gg2,gg3,gg4,gg5,gg6,gg7,gg8,gg9,gg10,gg11,gg12,gg13,gg14 \
  --report-json test/baselines/group_gemm_v12_nt_view.json
```

### 5.3 Flash-Grouped-MoE V5（30%）
```bash
# 全量 12 官方用例（case01..12，含 uniform 与 zipf alpha=1.2 skew）正确性、耗时与峰值显存评测
python3 baseline/Flash-Grouped-MoE/benchmark_flash_grouped_moe.py --moe-case all \
  --impl submission --submission src/flash_grouped_moe/submission.py \
  --report-json test/baselines/moe_v5.json
```

### 5.4 `rocprof` 微架构性能采样
> 注：DTK 26.04 的 `rocprof` 后处理硬编码 `/opt/dtk-26.04/bin/rocminfo`，且 `gfx936` 不支持采集 `TCC_*` 计数器（会触发 `Context Create failed`）；容器内亦无 `xprof`。请使用 `tools/rocprof.sh` 采集完整的 `SQ_*` / `GRBM_*` 硬件计数器。

```bash
bash tools/rocprof.sh --stats -i prof_out/metrics.txt -d prof_out/moe_v4 -o prof_out/moe_v4/case06.csv \
  python3 baseline/Flash-Grouped-MoE/benchmark_flash_grouped_moe.py --moe-case case06 --impl submission --check-only
```
