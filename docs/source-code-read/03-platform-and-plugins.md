# 第3章：平台抽象与插件系统

> 一句话：Platform 接口将硬件差异（CUDA/ROCm/CPU/TPU）隐藏在统一抽象后面，插件系统则允许第三方扩展模型、平台和 API 端点。

## 涉及文件

| 文件 | 行数 | 职责 |
|------|------|------|
| `vllm/platforms/interface.py` | ~1301 | Platform 抽象基类：定义 device_type、attention backend 选择等接口 |
| `vllm/platforms/cuda.py` | ~1020 | CudaPlatform：CUDA 平台实现（实际为 NvmlCudaPlatform/NonNvmlCudaPlatform 的别名，cuda.py:1018） |
| `vllm/platforms/__init__.py` | ~304 | 平台自动检测与全局 `current_platform` 单例 |
| `vllm/plugins/` | ~200 | 插件加载：基于 entry_points 的发现与注册机制 |
| `vllm/utils/import_utils.py` | ~200+ | `resolve_obj_by_qualname`(:104) 和 `import_pynvml`(:26)，平台检测链的关键节点 |
| `vllm/envs.py` | ~400+ | 环境变量定义：VLLM_* 全局开关汇总 |

## 关键问题（带着这些问题读）

1. `current_platform` 是如何在启动时确定的？平台检测的优先级顺序是什么？
2. Platform 接口中 `check_and_update_config()` 在什么时机被调用？它能修改哪些配置？
3. 第三方硬件如何通过 platform plugin 接入 vLLM？需要实现哪些最小接口？
4. `VLLM_*` 环境变量与 VllmConfig 之间是什么关系？谁的优先级更高？

## 调用链概览

```
vllm 启动
  → plugins/__init__.py: load_plugins_by_group("vllm.platform_plugins")
    → 发现并执行注册函数
  → platforms/__init__.py: 探测当前硬件 → 实例化 current_platform
  → VllmConfig 初始化时:
    → current_platform.check_and_update_config(vllm_config)
    → current_platform.get_attn_backend_cls() → 选择 attention 后端
```

## 官方文档参考

- `docs/design/plugin_system.md` — 插件类型、注册方式、兼容性保证的完整说明

## 详细笔记

> 阅读会话记录：
> - 2026-08-16 session: `first` — 已核实"首次访问 current_platform 触发 CUDA 平台检测"主调用栈并产出三行格式

### 调用链：`from vllm.platforms import current_platform` 时发生了什么

当任意代码执行 `from vllm.platforms import current_platform` 时，Python 在 `vllm.platforms` 模块的 `__dict__` 中找不到 `current_platform`（因为它不是模块级变量），于是调用模块的 `__getattr__("current_platform")`。这个 `__getattr__` 是整条探测链的入口：它加载插件、逐个试探硬件（CUDA/ROCm/TPU/…）、实例化对应的 Platform 类，然后缓存到 `_current_platform` 全局变量。后续再访问直接返回缓存，不再探测。

#### 源码调用栈（原始链路，贴着嵌套结构）

```
入口：from vllm.platforms import current_platform → 触发模块级 __getattr__
│
__getattr__("current_platform")                        platforms/__init__.py:261（定义）
 │  :276 处调用 ↓
 └→ resolve_current_platform_cls_qualname()             platforms/__init__.py:211（定义）
      │  :212 处调用 ↓
      ├→ load_plugins_by_group(PLATFORM_PLUGINS_GROUP)  plugins/__init__.py:36（定义）
      │    │  :42 处调用 ↓
      │    └→ entry_points(group="vllm.platform_plugins")   importlib.metadata（标准库）
      │         返回第三方注册的平台探测函数 dict
      │
      │  :216 处 for 循环遍历 chain(builtin_platform_plugins, platform_plugins)
      │  :219 处逐个调用探测函数 func()，对 CUDA 分支即：
      ├→ cuda_platform_plugin()                         platforms/__init__.py:59（定义）
      │    │  :65 处调用 ↓
      │    ├→ import_pynvml()                            utils/import_utils.py:26（定义）
      │    │    └→ import vllm.third_party.pynvml        :53  ← 加载自带的 pynvml
      │    │  :66 pynvml.nvmlInit()
      │    │  :74 pynvml.nvmlDeviceGetCount() > 0        ← 真正探测硬件
      │    │  :75 处调用 ↓
      │    ├→ vllm_version_matches_substr("cpu")         platforms/__init__.py:18（定义）
      │    │    └→ importlib.metadata.version("vllm")    :25  ← 检查版本字符串不含 "cpu"
      │    │  :86 pynvml.nvmlShutdown()
      │    └→ 返回 "vllm.platforms.cuda.CudaPlatform"   :107
      │
      │  :243-244 分支：唯一内置插件激活，再调一次 builtin_platform_plugins["cuda"]()
      └→ 返回 qualname 字符串 "vllm.platforms.cuda.CudaPlatform"
 │
 │  :277 处调用 ↓
 ├→ resolve_obj_by_qualname("vllm.platforms.cuda.CudaPlatform")
 │    utils/import_utils.py:104（定义）
 │    │  :109 importlib.import_module("vllm.platforms.cuda")
 │    └→ getattr(module, "CudaPlatform")                :110
 │         CudaPlatform = NvmlCudaPlatform（cuda.py:1018，模块加载时已决定）
 │
 └→ CudaPlatform()                                      :277 尾部 ()  ← 实例化
      赋值给 _current_platform，后续访问直接返回缓存
```

#### 三行格式（每步：做什么 / 调用链 / 补充）

```
① __getattr__：模块级惰性入口，首次访问 current_platform 时触发探测
   vllm/platforms/__init__.py:261 __getattr__ → :276 resolve_current_platform_cls_qualname
   ── _current_platform 全局变量充当单例缓存；非首次访问直接返回，不再探测

② resolve_current_platform_cls_qualname：汇总所有平台探测函数并逐个试探
   platforms/__init__.py:211 resolve_current_platform_cls_qualname → :212 load_plugins_by_group → :216 for 循环 chain(builtin, oot) → :219 func()
   ── :212 先调 load_plugins_by_group 收集第三方插件(→③)；返回后 :216 把内置 builtin_platform_plugins 和第三方拼起来遍历，:219 逐个调 func()（对 cuda 即→④）

③ load_plugins_by_group：通过 importlib.metadata.entry_points 发现第三方平台插件
   plugins/__init__.py:36 load_plugins_by_group → :42 entry_points(group=…) → :69 plugin.load()
   ── VLLM_PLUGINS 环境变量可限制加载范围；返回 dict[name, callable]；被②:212 调用

④ cuda_platform_plugin：CUDA 探测函数，用 pynvml 查 GPU 数量
   platforms/__init__.py:59 cuda_platform_plugin → :65 import_pynvml → :66 nvmlInit → :74 nvmlDeviceGetCount
   ── 被②:219 的 func() 调用；额外调 vllm_version_matches_substr("cpu")(:75) 排除 CPU 构建；Jetson 走单独分支(:101)

⑤ resolve_obj_by_qualname：将 qualname 字符串转为实际 Python 类对象
   platforms/__init__.py:277 resolve_obj_by_qualname → import_utils.py:109 import_module → :110 getattr
   ── CudaPlatform 在 cuda.py:1018 模块加载时已决议为 NvmlCudaPlatform 或 NonNvmlCudaPlatform

⑥ CudaPlatform()：实例化平台对象，赋值给 _current_platform
   platforms/__init__.py:277 CudaPlatform()
   ── 此后全局单例；Platform 基类无 __init__ 逻辑，实例化仅创建对象
```

#### builtin_platform_plugins 互斥性与优先级
**互斥性**
```
if len(activated_oot_plugins) >= 2:
   raise RuntimeError(
      "Only one platform plugin can be activated, but got: "
      f"{activated_oot_plugins}"
   )
```
**cuda 与 cpu**
```
# 正常构建（版本如 0.8.5）："cpu" not in "0.8.5" → CUDA 激活，CPU 不激活
# CPU 构建（版本如 0.8.5+cpu）："cpu" in "0.8.5+cpu" → CUDA 主动退出，CPU 激活
AIInfra/vllm/vllm/platforms/__init__.py:73
is_cuda = (
      pynvml.nvmlDeviceGetCount() > 0
      and not vllm_version_matches_substr("cpu")
)
```

#### Platform 接口中 `check_and_update_config()` 在什么时机被调用？它能修改哪些配置？
唯一一处调用位置，VllmConfig初始化时
```
AIInfra/vllm/vllm/config/vllm.py:1538
current_platform.check_and_update_config(self)
```
- parallel_config — 分布式执行：TP/PP 切分、Ray/多进程后端选择
- model_config — 模型本身：HF 模型路径、dtype、max_model_len、量化方式
- scheduler_config — 请求调度：max_num_seqs、chunked prefill、抢占策略
- offload_config — 权重卸载：将模型权重从 GPU 卸载到 CPU/磁盘以省显存
- compilation_config — 图编译：torch.compile 模式、CUDAGraph 捕获策略

#### `VLLM_*` 环境变量与 VllmConfig 优先级

没有统一规则，每个变量在 `VllmConfig.__post_init__`（vllm.py）中逐个处理，分三种模式：

**模式 1：环境变量优先，未设则自动推断**
```python
# vllm.py:624 — VLLM_USE_V2_MODEL_RUNNER
use_v2_model_runner = envs.VLLM_USE_V2_MODEL_RUNNER
if use_v2_model_runner is not None:
    return use_v2_model_runner          # 用户设了，直接用
# ... 否则根据模型架构等条件自动决定
```

**模式 2：代码自动设环境变量，用户可显式覆盖**
```python
# vllm.py:1259 — VLLM_USE_BREAKABLE_CUDAGRAPH
if "VLLM_USE_BREAKABLE_CUDAGRAPH" not in os.environ:  # 用户没设
    os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "1"   # 代码自动开启
# 用户显式设了 =0 → 尊重用户，不覆盖
```

**模式 3：直接读环境变量，无对应 Config 字段**
```python
# vllm.py:733 — VLLM_TRACE_FUNCTION
if envs.VLLM_TRACE_FUNCTION:   # 纯开关，不映射到任何 Config 字段
    ...
```

`envs.py` 只负责声明和读取（`environment_variables` dict + `__getattr__` 惰性取值），优先级逻辑全在 `vllm.py` 的各处 if/elif 里。

## 反馈给规划Agent

- [x] 骨架中 `vllm/platforms/cuda.py` 行数标注 `~1020` 准确，但 `CudaPlatform` 实际是 `NvmlCudaPlatform`/`NonNvmlCudaPlatform` 的别名（cuda.py:1018），可在涉及文件表补充说明此拆分 → **已处理：涉及文件表已补充说明**
- [x] `check_and_update_config` 的调用点在 `vllm/config/vllm.py:1538`（`__post_init__` 内），属于第1章（配置初始化）与第3章的交叉点，建议在两章之间建立交叉引用 → **已处理：README 官方文档对照中标注交叉引用**
- [x] `vllm/utils/import_utils.py` 中的 `resolve_obj_by_qualname`（:104）和 `import_pynvml`（:26）是平台检测链的关键节点，但未出现在涉及文件列表中，建议补充 → **已处理：已加入涉及文件表**
