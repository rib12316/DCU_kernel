# 第四届全国先进计算技术创新大赛（海光赛题）—— 大模型算子在 DCU 上的高性能实现与优化

本仓库包含面向 **海光 DCU BW1000 (`gfx936`)** 从零自研的三大核心前向算子 HIP C++ 高性能实现、全量正确性校验套件、`rocprof` 微架构分析证据链与完整技术报告（[report.md](report.md)）。

**合规承诺**：全部三大提交算子的核心计算均为 **100% 自研 HIP C++ / `v_mmac_f32_16x16x16_bf16` 矩阵核心 Kernel**，**严禁且未链接/调用任何 `rocBLAS`、`hipBLASLt`、`MIOpen` 或 `torch.nn.functional.grouped_mm`**（每次 `./build.sh` 自动执行 `readelf -d` 零依赖校验）。

---

## 1. 实测硬件与软件栈规格（BW1000 / `gfx936`）

| 项目 | 实测值 | 来源 / 证据 |
| --- | --- | --- |
| 设备架构 / Target | `BW`, `gfx936:sramecc+:xnack-` (`--offload-arch=gfx936`) | `rocminfo`, `hipGetDeviceProperties` |
| 计算单元 / 阵核 | 80 CUs (4 SIMDs/CU, 8 SEs), Wavefront = 64 | `rocminfo` |
| 实测 VGPR 文件 | **512 arch VGPRs / SIMD**（2 waves/SIMD × 256 VGPRs 零溢出；注意 DTK Clang 默认按 256 VGPRs/SIMD 限额） | `rocprof` (`prof_out/gg_final/`, `prof_out/moe_final/`) |
| 片上存储 | 64 KB LDS / CU, 32 KB L1 / CU, 8 MB L2 | `hipGetDeviceProperties`, `bench_peak` |
| 显存与频率 | 64.0 GB HBM (`65,759,924 KB`), 1500 MHz (`GRBM` 实测 ~1.5 GHz), 1000 W TDP | `hy-smi`, `prof_out/peak/` |
| 实测矩阵核峰值 | **`388.42 TFLOPS`** 纯 `v_mmac_f32_16x16x16_bf16` 峰值；单自研 `256×256×64` GEMM 达 **`176.02 TFLOPS`** | `build/bench_peak`, `prof_out/peak/` |
| 软件环境 | DTK 26.04 (`/opt/dtk`), PyTorch 2.11.0 (HIP 6.3), Python 3.10, GCC/Ninja | `hipcc --version`, `torch.__version__` |

---

## 2. 成果总览（100% 精度通过 + 零 Vendor BLAS + 零 VGPR Spill）

| 算子（线上权重） | 最终版本 | 正确性通过率 | 关键精度指标 | 关键性能与加速比 | Profile 证据 |
| --- | --- | --- | --- | --- | --- |
| **Flash-KDA (40%)** | **V3** (`build/flash_kda.so`) | **30 / 30 (100%)** (`bf16`/`none`/`fp32`) | `cos_diff ≤ 2.77e-5` (`< 1e-4`), gated `none` `amax ≤ 9.77e-4` | `fixed_8192`: **9.08 ms (47.4×)**; `varlen_15360`: **14.26 ms (37.1×, 0.93 µs/tok)**; 全量 **30.3×–49.1×** | `prof_out/kda_final/` |
| **Group-GEMM (30%)** | **V9** (`build/group_gemm_ext.so`) | **50 / 50 (100%)** (`14 NT-contig + 16 NT-view + 20 NN/TN`) | `allclose` 全过, `rel_res ≤ 5.63e-5` (`≤ 1e-3`) | `NT-contig` 峰值 **147.42 TF** (`gg10`), `gg8` **130.22 TF**, `gg13` **121.97 TF**, `gg14` **2.37×** vs loop; `NT-view` `gg1–5` **33.4–34.7 TF**（超越 hipBLASLt） | `prof_out/gg_final/` |
| **Flash-Grouped-MoE (30%)** | **V2** (`build/flash_grouped_moe_ext.so`) | **12 / 12 (100%)** (`case01..12`, `< 22.2 GiB` VRAM) | `fail_ratio ≤ 5.11e-8` (`< 0.01`, 超越门槛 200,000×), 零 NaN/Inf | `case01`: **11.28 ms (8.73×)**; `case05`: **63.08 ms (6.25×)**; `case06`: **95.73 ms (4.27×)**; `case12`: **103.50 ms (3.86×, V2/V1 1.90×)**; 全量 **3.86×–8.73×** | `prof_out/moe_final/` |

---

## 3. 代码仓库结构

```text
DCU_kernel/
├── README.md                         # 本文件：环境规格、一键构建与复现命令
├── report.md                         # 完整技术报告：架构设计、优化迭代、双口径性能表、rocprof 证据链与合规声明
├── build.sh                          # 一键编译脚本（CMake 测试 + 3 个 PyTorch 扩展 + ELF 零 Vendor 库审计）
├── CMakeLists.txt                    # 自动探测 DTK/HIP 与 gfx936，构建独立 HIP 烟雾/屋顶线程序
├── include/
│   └── ops.h                         # 三大算子统一 C++/HIP 启动头文件
├── src/
│   ├── common/
│   │   └── mma_gfx936.hpp            # 原生 v_mmac_f32_16x16x16_bf16 封装、lane 映射、BF16 转换与 LDS Swizzle
│   ├── flash_kda/                    # Flash-KDA V3（4-WG/CU WY 融合、并行 4 步倍增求逆、单 v_mmac Mqk@U）
│   ├── group_gemm/                   # Group-GEMM V9（4-tier 二进制余数拆分、512-thr BK=64 宽瓦片、零溢出）
│   └── flash_grouped_moe/            # Flash-Grouped-MoE V2（全异步排布、融合 GEMM1-SwiGLU、融合 GEMM2-Scatter、submission.py）
├── test/
│   ├── verify_all.sh                 # 一键合规审计 + 三大算子正确性回归脚本（支持 --quick）
│   ├── test_mma_smoke.hip            # gfx936 原生矩阵核 lane 映射烟雾测试
│   ├── bench_peak.hip                # BW1000 算力/带宽屋顶线微基准
│   ├── run_baselines.py              # 基线复现脚本
│   └── baselines/                    # 全量基线与各版本迭代 JSON 评测结果
├── baseline/                         # 参考评测与 Golden 校验脚本（FlashKDA / GroupGemm / Flash-Grouped-MoE）
├── tools/
│   ├── rocprof.sh                    # DTK 26.04 rocprof 包装脚本（修复 /opt/dtk-26.04/bin/rocminfo 硬编码路径）
│   └── rocprof_patch/                # 仅修改 rocminfo PATH 解析的 tblextr.py 副本
└── prof_out/                         # 归档的 rocprof 硬件计数器 CSV 与统计表（kda_final, gg_final, moe_final 等）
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

# 编译并运行 gfx936 原生矩阵核烟雾测试
./build.sh test

# 一键运行三大算子合规审计与正确性验证（--quick 快速回归，无参数全量验证）
./test/verify_all.sh --quick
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

### 5.1 Flash-KDA（40%）
```bash
# 全量 30 用例正确性验证（fixed + varlen + 边界 + nogate × bf16/none/fp32 状态模式）
python3 baseline/FlashKDA/test_fwd.py --impl custom --module-path build/flash_kda.so --chunks 16

# 官方 10 用例 × 3 状态模式性能评测
python3 baseline/FlashKDA/benchmark.py --impl custom --module-path build/flash_kda.so \
  --warmup 10 --iters 50 --repeats 3 --report-json test/baselines/flash_kda_final.json
```

### 5.2 Group-GEMM（30%）
```bash
# NT-view 16 用例（gg1..gg14 + empty_group + zipf_skew）正确性与性能评测
python3 baseline/GroupGemm/grouped_gemm_ref.py --impl custom \
  --custom-module src/group_gemm/wrapper.py --layouts NT \
  --cases gg1,gg2,gg3,gg4,gg5,gg6,gg7,gg8,gg9,gg10,gg11,gg12,gg13,gg14,empty_group,zipf_skew \
  --report-json test/baselines/group_gemm_final_nt_view.json

# NN / TN 多布局 20 用例正确性验证
python3 baseline/GroupGemm/grouped_gemm_ref.py --impl custom \
  --custom-module src/group_gemm/wrapper.py --layouts NN,TN --check-only \
  --cases gg1,gg6,gg7,gg8,gg10,gg11,gg12,gg14,empty_group,zipf_skew \
  --report-json test/baselines/group_gemm_custom.json
```

### 5.3 Flash-Grouped-MoE（30%）
```bash
# 全量 12 官方用例（case01..12，含 uniform 与 zipf alpha=1.2 skew）正确性、耗时与峰值显存评测
python3 baseline/Flash-Grouped-MoE/benchmark_flash_grouped_moe.py \
  --moe-case all --impl submission --submission src/flash_grouped_moe/submission.py \
  --report-json test/baselines/moe_final.json
```

### 5.4 `rocprof` 微架构性能采样
> 注：DTK 26.04 的 `rocprof` 后处理硬编码 `/opt/dtk-26.04/bin/rocminfo`，且 `gfx936` 不支持采集 `TCC_*` 计数器（会触发 `Context Create failed`）。请使用 `tools/rocprof.sh` 采集 `SQ_*` / `GRBM_*` 计数器。

```bash
printf "pmc: SQ_WAVES SQ_INSTS_VALU SQ_INSTS_LDS SQ_INSTS_VMEM_RD SQ_INSTS_VMEM_WR\n" > /tmp/m.txt
bash tools/rocprof.sh --stats -i /tmp/m.txt -d prof_out/kda_final -o prof_out/kda_final/kda_final.csv \
  python3 baseline/FlashKDA/benchmark.py --impl custom --module-path build/flash_kda.so \
  --cases fixed_8192,varlen_1024_2048_4096_8192 --modes bf16 --warmup 1 --iters 2 --repeats 1
```
