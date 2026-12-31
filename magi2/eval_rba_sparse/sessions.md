## 按实测进程复现

以下 32 个进程组覆盖 218 条单副本成功记录。每行独立启动，按原进程的顺序保留计时请求，包含配对预热；末尾失败请求和纯失败进程不重放。先按 [环境与准备](README.md) 设置全新的 WORK、OUT。每一节只在已登记、复读并实机核验空闲的卡上运行。驱动缓存、JIT 和故障前后的历史状态不能由命令恢复。

### 8 卡 · 单副本

```bash
test -n "$WORK" && test -n "$OUT" || exit 1
unset B1_EP_TILE B1_FI_TILE B1_SG_KEEP B1_TRIM_DECODE B1_NATIVE B1_TILED B1_GATE
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 B1_RESERVED=0,1,2,3,4,5,6,7
export MAGI2_DISABLE_QUACK=1 NCCL_NVLS_ENABLE=0 NCCL_ALGO='^NVLS' PYTORCH_ALLOC_CONF=expandable_segments:True
python3 -u run.py P --only P_P02_2s_720 P_P02_5s_720 P_P02_10s_720 P_P02_10s_540 P_P03_5s_720 P_P04_5s_720 P_P05_5s_720 P_P07_5s_720 P_P08_5s_720 P_P09_5s_720 P_P10_5s_720 P_P05_10s_720 P_P10_10s_720 P_WOK_10s_720 P_P02_5s_720_repeat P_P02_10s_720_repeat
python3 -u run.py D --only D_P02_2s_720 D_P02_5s_720 D_P02_10s_720 D_P02_10s_540 D_P03_5s_720 D_P04_5s_720 D_P05_5s_720 D_P07_5s_720 D_P08_5s_720 D_P09_5s_720 D_P10_5s_720 D_P05_10s_720 D_P10_10s_720 D_WOK_10s_720 D_P02_5s_720_repeat D_P02_10s_720_repeat D_P02_15s_720
python3 -u run.py V --only V_P02_2s_720 V_P02_5s_720 V_P02_10s_720 V_P02_10s_540 V_P02_5s_720_repeat V_P02_10s_720_repeat V_P02_15s_720
python3 -u run.py H --only H_P02_2s_720 H_P02_5s_720 H_P02_10s_720 H_P02_10s_540 H_P03_5s_720 H_P04_5s_720 H_P05_5s_720 H_P07_5s_720 H_P08_5s_720 H_P09_5s_720 H_P10_5s_720 H_P05_10s_720 H_P10_10s_720 H_WOK_10s_720 H_P02_5s_720_repeat H_P02_10s_720_repeat
python3 -u run.py L --only L_P02_2s_720
python3 -u run.py StockD --only StockD_P02_5s_720
python3 -u run.py StockV --only StockV_P02_5s_720
python3 -u run.py Stock --only Stock_P02_4s_720
B1_EP_TILE=32768 python3 -u run.py P15 --only P15_P02_15s_720 P15_P02_15s_720_repeat
```

```bash
B1_EP_TILE=32768 python3 -u run.py H --only H_P02_2s_720_prime H_P02_2s_720_repeat H_P02_10s_540_prime H_P02_10s_540_repeat H_P02_15s_720 H_P02_15s_720_repeat
python3 -u run.py P --only P_P02_2s_720_prime P_P02_2s_720_repeat P_P02_10s_540_prime P_P02_10s_540_repeat
python3 -u run.py LX --only LX_P02_5s_720 LX_P02_10s_720 LX_P02_15s_720
python3 -u run.py HX --only HX_P02_5s_720 HX_P02_10s_720 HX_P02_15s_720
python3 -u run.py O --only O_P02_5s_720 O_P02_5s_720_repeat O_P02_10s_720 O_P02_10s_720_repeat O_P03_5s_720 O_P04_5s_720 O_P05_5s_720 O_P07_5s_720 O_P08_5s_720 O_P09_5s_720 O_P10_5s_720 O_P05_10s_720 O_P10_10s_720 O_WOK_10s_720
python3 -u run.py D --only D_P02_2s_720_prime D_P02_2s_720_repeat D_P02_10s_540_prime D_P02_10s_540_repeat D_P02_15s_720_prime D_P02_15s_720_repeat
python3 -u run.py V --only V_P02_2s_720_prime V_P02_2s_720_repeat V_P02_10s_540_prime V_P02_10s_540_repeat V_P02_15s_720_prime V_P02_15s_720_repeat
B1_FI_TILE=114688 python3 -u run.py O --only O_P02_15s_720 O_P02_15s_720_repeat
python3 -u run.py ON --only ON_P02_5s_720 ON_P02_5s_720_repeat ON_P02_10s_720 ON_P02_10s_720_repeat ON_P03_5s_720 ON_P04_5s_720 ON_P05_5s_720 ON_P07_5s_720 ON_P08_5s_720 ON_P09_5s_720 ON_P10_5s_720 ON_P05_10s_720 ON_P10_10s_720 ON_WOK_10s_720 ON_P02_15s_720 ON_P02_15s_720_repeat
python3 -u run.py OX --only OX_P02_5s_720 OX_P02_5s_720_repeat OX_P02_10s_720 OX_P02_10s_720_repeat OX_P02_15s_720 OX_P02_15s_720_repeat
python3 -u run.py ONS --only ONS_P02_5s_720 ONS_P02_5s_720_repeat ONS_P02_10s_720 ONS_P02_10s_720_repeat ONS_P02_15s_720 ONS_P02_15s_720_repeat
```

```bash
B1_FI_TILE=114688 python3 -u run.py OS --only OS_P02_5s_720 OS_P02_5s_720_repeat OS_P02_10s_720 OS_P02_10s_720_repeat OS_P02_15s_720 OS_P02_15s_720_repeat
python3 -u run.py S --only S_P02_5s_720 S_P02_5s_720_repeat S_P02_10s_720 S_P02_10s_720_repeat S_P03_5s_720 S_P04_5s_720 S_P05_5s_720 S_P07_5s_720 S_P08_5s_720 S_P09_5s_720 S_P10_5s_720 S_P05_10s_720 S_P10_10s_720 S_WOK_10s_720 S_P02_15s_720 S_P02_15s_720_repeat
python3 -u run.py D --only D_P09_10s_720
python3 -u run.py V --only V_P09_10s_720
python3 -u run.py SO --only SO_P02_5s_720 SO_P02_5s_720_repeat SO_P02_10s_720 SO_P02_10s_720_repeat SO_P02_15s_720 SO_P02_15s_720_repeat
python3 -u run.py SF --only SF_P02_5s_720 SF_P02_5s_720_repeat SF_P02_10s_720 SF_P02_10s_720_repeat SF_P03_5s_720 SF_P04_5s_720 SF_P05_5s_720 SF_P07_5s_720 SF_P08_5s_720 SF_P09_5s_720 SF_P10_5s_720 SF_P05_10s_720 SF_P10_10s_720 SF_WOK_10s_720
python3 -u run.py SU --only SU_P02_5s_720 SU_P02_5s_720_repeat
B1_SG_KEEP=32 python3 -u run.py SF --only SF_P02_15s_720 SF_P02_15s_720_repeat
B1_TRIM_DECODE=1 python3 -u run.py SU --only SU_P02_10s_720 SU_P02_10s_720_repeat SU_P03_5s_720 SU_P04_5s_720 SU_P05_5s_720 SU_P07_5s_720 SU_P08_5s_720 SU_P09_5s_720 SU_P10_5s_720 SU_P05_10s_720 SU_P10_10s_720 SU_WOK_10s_720
B1_SG_KEEP=32 B1_TRIM_DECODE=1 python3 -u run.py SU --only SU_P02_15s_720 SU_P02_15s_720_repeat
```

### 8 卡 · 两个四卡副本

沿用本节八卡设置，使用未写入过双副本结果的 OUT。完成后核验空闲并释放不再使用的卡。

```bash
python3 -u replicas.py
```

### 4 卡 · 单副本

```bash
test -n "$WORK" && test -n "$OUT" || exit 1
unset B1_EP_TILE B1_FI_TILE B1_SG_KEEP B1_TRIM_DECODE B1_NATIVE B1_TILED B1_GATE
export CUDA_VISIBLE_DEVICES=0,1,2,3 B1_RESERVED=0,1,2,3
export MAGI2_DISABLE_QUACK=1 NCCL_NVLS_ENABLE=0 NCCL_ALGO='^NVLS' PYTORCH_ALLOC_CONF=expandable_segments:True
python3 -u run.py S4B --only S4B_P02_5s_720 S4B_P02_5s_720_repeat S4B_P02_10s_720 S4B_P02_10s_720_repeat S4B_P03_5s_720 S4B_P04_5s_720 S4B_P05_5s_720 S4B_P07_5s_720 S4B_P08_5s_720 S4B_P09_5s_720 S4B_P10_5s_720 S4B_P05_10s_720 S4B_P10_10s_720 S4B_WOK_10s_720
python3 -u run.py R4B --only R4B_P02_2s_720 R4B_P02_5s_720 R4B_P02_5s_720_repeat R4B_P02_10s_720 R4B_P02_10s_720_repeat R4B_P02_10s_540 R4B_P02_15s_720 R4B_P02_15s_720_repeat
```
