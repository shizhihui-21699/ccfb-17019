# jit_harden — 自研脚本引擎 JIT 加固库

针对“即时编译喷射（JIT spraying）+ 越界写跳入执行”的威胁，为脚本引擎的
JIT 编译器提供四项加固：**常量致盲、W^X 写/执行互斥、代码布局随机化、
协作式安全点**。本仓库在 Apple Silicon（arm64, macOS 26）上完整实现并
端到端验证，同时为 Linux 双映射与传统 mprotect 平台提供同构实现。

## 威胁模型与对策总览

| 攻击/难点 | 对策 | 关键文件 |
|---|---|---|
| 脚本作者用精心挑选的整数常量在机器码里拼出可用指令（JIT spraying） | 常量致盲：代码页只落地 `V^K`，使用点 `eor K` 还原；不发射 literal pool | `arm64/macro_assembler_arm64.hpp`, `x86_64/assembler_x86_64.hpp` |
| 代码页可写又可执行，越界写即可注入 | W^X：代码页任一时刻只有 W 或 X，从不同时具备 | `wx_memory.*` |
| 补丁（IC/去优化）频繁回写已生成代码 | 主路径走 RW 数据页间接槽，8 字节原子写，**代码页零改动** | `code_manager.*`, 宏汇编器 `callSlot/jumpSlot` |
| 多线程下翻页权限与执行线程冲突 | MAP_JIT 每线程写开关 / 双映射别名；必须改代码页时用协作式安全点 | `wx_memory.*`, `safepoint.*` |
| 致盲指令拖慢热点循环帧 | key 只在函数序言加载一次（callee-saved 寄存器）；块间填充只放在非循环边 | 宏汇编器 + `benchmark.cpp` |

## 1. 常量致盲（constant blinding）

- 每个编译单元由 CSPRNG（macOS `SecRandomCopyBytes` / Linux `getrandom`）
  生成一个 64 位随机 key `K`，存放在**独立的 RW 数据页**的 key 槽里，
  key 本身永不进入代码页。
- 函数序言把 `K` 加载到一个 callee-saved 寄存器（默认 `x20`），整个函数
  复用——热点循环里**零重复加载**。
- 攻击者可控常量 `V` 以 `V^K` 形式经 `movz/movk` 拆成 16 位立即数落地
  （arm64 上不存在连续 8 字节的喷射面），使用点再 `eor x20` 还原。
  代码页逐字节扫描永远找不到 `V`（见 `test_blinding_arm64`、
  `test_spray_x86`）。
- 小立即数（计数 0/1 等，无可利用位宽）默认不致盲，避免无谓开销；
  代码指针等强制致盲。每次常量使用相对朴素实现只多 1 条 `eor`。

## 2. W^X 与三种平台策略

`WXMemory` 在构造时做**只看系统调用返回码**的运行时能力探测（绝不故意
写受保护页来触发信号——Mach 内存异常先于 BSD 信号投递，`siglongjmp`
恢复不可靠），按结果选模式：

- **A. `MapJitThreadSwitch`**：`MAP_JIT` + `pthread_jit_write_protect_np`。
  写保护是每线程状态，补丁线程打开自己的写开关时，其它执行线程仍处于
  只读可执行态，互不干扰。在支持该语义的旧内核/虚拟化环境启用
  （编译期 `JIT_HARDEN_ENABLE_THREAD_SWITCH`）。
- **B. `DualMapping`（Linux）**：`memfd_create` 同一块物理内存建两个
  虚拟别名——RW 别名只写、RX 别名只执行。补丁写 RW 别名后刷 icache。
- **C. `MprotectSafepoint`（本机实测路径与通用兜底）**：`MAP_JIT`
  纯 RW 映射，在**纯 RW 与纯 RX 两个状态之间 `mprotect` 翻转**。
  现行 Apple Silicon 内核禁止“给可执行页叠加写权限”（普通 RWX `mmap`
  直接 `EACCES`，RX→RWX 也被拒），但允许纯 RW↔RX 切换，因此 W^X
  不变量由内核强制。运行期多指令补丁由 `SafepointManager` 把所有 JIT
  线程停在回边安全点后再翻页。

> 实测环境（Mac16,9 / M 系列 / macOS 26.5）：普通 `PROT_READ|WRITE|EXEC`
> 匿名映射返回 `EACCES`；`MAP_JIT` 区域只有**初始纯 RW** 形态可写，
> RWX/RX 形态写即 `SIGBUS`，故最终选用策略 C。代码与数据 arena 分离，
> 数据页永远是 RW、永不带 X。

## 3. IC / 去优化：数据页间接槽（默认零代码页写入）

JIT 代码对每个内联缓存点只发射 `adrp + ldr + br/blr`，目标地址存在
RW 数据页的 8 字节槽里。更新 IC 或去优化 = 对该槽一次 release 序的
原子写（`patchDataSlot`）：

- 不修改任何代码字节，因此无需安全点、无需 icache 失效、无翻页；
- 执行线程下一次 `ldr` 自然读到新目标，天然无多线程冲突。

只有“必须改写多条已生成指令”的少见场景才走 `patchCode`，并按平台
自动选择写窗口策略（mprotect 平台自动包一层全局安全点）。

## 4. 布局随机化

- 入口随机 slack：每个编译单元安装时在函数起点前插入 0..N 条规范
  nop，外部入口整体平移，同一脚本重复编译布局都不同。
- 基本块间随机 nop 填充：只允许插在**未绑定标签之前**（即进入基本块
  的边上），断言保证不会落到循环回边这类每轮执行的热路径。
- 所有控制流经 Label 重定位，插入填充后按最终偏移回填，控制流不被破坏。

## 5. 协作式安全点

JIT 循环回边发射轮询桩：数据页 `ldrb` + `cbnz`，标志为 0 时热路径仅
两条预测正确的指令、无系统调用。需要全局停线程时置位，线程在下一个
回边进入 `jit_harden_safepoint_poll` 阻塞，请求方等所有 mutator parked
后执行 mprotect 补丁，结束唤醒（`test_safepoint`）。

## 目录结构

```
include/jit_harden/
  rng.hpp                      CSPRNG 与确定性测试 RNG
  assembler.hpp                与架构无关的 CodeBuffer/Label/重定位
  wx_memory.hpp                W^X 内存与写窗口
  safepoint.hpp                协作式安全点
  code_manager.hpp             编译单元安装、随机布局、补丁入口
  arm64/assembler_arm64.hpp    AArch64 手工编码（无 literal pool）
  arm64/macro_assembler_arm64.hpp  致盲/间接槽/安全点桩/标准帧
  x86_64/assembler_x86_64.hpp  x86_64 发射层（喷射对照实验）
src/                           上述头文件的平台实现
tests/                        单元测试 + 喷射对照 + 帧耗时基准
config/jit.entitlements       本地测试用 JIT 授权（adhoc 签名）
```

## 构建与测试

```sh
make check        # 构建并运行全部测试与基准
```

Apple Silicon 上二进制需要 JIT 授权，Makefile 已用
`config/jit.entitlements`（`com.apple.security.cs.allow-jit`）做 adhoc
签名。当前实测结果：

- `test_blinding_arm64`：代码页扫描无原始常量、致盲常量端到端正确还原、
  多编译单元镜像互异；
- `test_wx`：对代码页直接写触发保护异常；IC 数据槽补丁前后代码页字节
  完全一致且执行结果即时切换；代码页补丁经写窗口生效；
- `test_layout`：8 次编译入口地址/布局互异且全部可正确执行；
- `test_safepoint`：安全点存活期所有线程 parked，嵌套安全点正常；
- `test_spray_x86`：朴素发射下 8 字节 gadget 完整出现（VULNERABLE），
  致盲后该模式及任意 4 字节子串全部消失（HARDENED）；
- `benchmark`：5000 万次热点循环，致盲相对朴素开销约 +2~3%，
  块间填充对帧耗时影响 ≈0（不在循环边上）。

## 集成到真实引擎的注意点

1. 致盲阈值（默认 >32 位强制）应结合脚本常量来源调整；指针、函数地址
   一律 `forceSecret`。
2. 多指令代码页补丁务必确保目标块不会被并发执行（先用数据槽去优化摘链，
   或经安全点）；单字节/单指令原子补丁可放宽。
3. arm64 `adrp` 只覆盖 ±4GB，数据 arena 与代码 arena 需邻接分配
   （本库以 hint 邻接 mmap，安装时有范围断言兜底）。
4. 部署到支持每线程 JIT 写开关的环境时，定义
   `JIT_HARDEN_ENABLE_THREAD_SWITCH` 并验证 `probeThreadSwitchWritable`。
