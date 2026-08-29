# 第9章：GPU Model Runner

> 一句话：GPUModelRunner 是模型前向执行的直接驱动者，负责将调度输出转换为 GPU 张量、管理 CUDAGraph 捕获/回放、以及协调 attention 元数据。

## 涉及文件

| 文件 | 行数 | 职责 |
|------|------|------|
| `vllm/v1/worker/gpu_model_runner.py` | ~7967 | 核心文件：输入准备、模型执行、CUDAGraph 管理、warmup |
| `vllm/v1/worker/gpu_input_batch.py` | ~1155 | InputBatch：维护当前批次的 token IDs、位置、采样参数等 |
| `vllm/v1/worker/block_table.py` | ~442 | BlockTable：管理请求到物理 KV Cache block 的映射表 |
| `vllm/v1/cudagraph_dispatcher.py` | ~200+ | CudagraphDispatcher：根据批次特征选择 FULL/PIECEWISE/NONE 模式 |
| `vllm/forward_context.py` | ~200+ | ForwardContext：前向传播的全局上下文（attention metadata、CG 模式） |

## 关键问题（带着这些问题读）

1. `execute_model()` 的完整流程？从 SchedulerOutput 到 SamplerOutput 经历了哪些步骤？
2. 输入张量（input_ids、positions、block_table）是如何从 InputBatch 准备的？prefill 和 decode 有何不同？
3. CUDAGraph 的捕获时机是什么？`_dummy_run()` 如何模拟真实推理来捕获图？
4. CudagraphDispatcher 如何根据 BatchDescriptor（num_tokens、uniform）选择运行模式？
5. 为什么这个文件有近 8000 行？它的主要职责边界在哪？

## 调用链概览

```
Worker.execute_model(scheduler_output):
  → GPUModelRunner.execute_model(scheduler_output)
    1. _update_states(scheduler_output)  # 更新 InputBatch
    2. _prepare_inputs()                 # 构建 input_ids, positions, attn_metadata
    3. CudagraphDispatcher.dispatch()    # 决定 CG 运行模式
    4. set_forward_context(...)          # 设置全局上下文
    5. model(input_ids, positions, ...)  # 执行模型前向
       → CUDAGraphWrapper: 捕获或回放
    6. Sampler(hidden_states)            # 采样下一个 token
    → 返回 ModelRunnerOutput
```

## 官方文档参考

- `docs/design/cuda_graphs.md` — CUDAGraph 模式详解、CudagraphDispatcher 设计
- `docs/design/arch_overview.md` — Model Runner 一节

## 本次阅读校准

> source-profiler 于 2026-08-28 访谈生成，供 source-reader 定制文档

- Q 主力语言/背景？ → A Python 为主，熟内存/GC，沿用第7、8章设定
- Q 学本章重心？（设计思想 / 底层执行 / 兼顾） → A 设计思想 + 底层执行兼顾
- Q 产出深度？ → A **逐行搞懂主线实现**
- Q 6 个核心技术点熟悉度（InputBatch 持久批次状态 / _prepare_inputs 输入构建 / CUDAGraph 捕获回放 / FULL vs PIECEWISE 模式 / CudagraphDispatcher 调度 / ForwardContext 全局上下文）？ → A **全部不熟悉**，六个都要逐行展开
- Q 使用疑问？ → A 两个：①为什么启动时要 warmup（看到 Capturing CUDA graphs 进度条，想知道在干什么） ②为什么 prefill 和 decode 走的路径不一样
- Q 本章主线场景？（候选：①一步 decode 完整执行 ②混合 prefill+decode 批次 ③CUDAGraph warmup+捕获全流程 ④递进三段：先③再②再①） → A **选④递进三段**：先讲启动捕获（③），再讲混合批次执行（②），最后讲纯 decode 回放（①），递进式建立全貌
- Q [CUDAGraph 捕获/回放] 解释切入？ → A **先讲"为什么需要"再看代码**：先用 2-3 句讲清 kernel launch 开销问题和 CUDAGraph 的录制-回放思路，再进入源码流程
- Q [FULL vs PIECEWISE 模式] 解释切入？ → A **用图示对比**：画出 FULL（整图含 attn，metadata 固定→只能 uniform decode）vs PIECEWISE（attn 在图外动态执行→能处理混合批次）的边界图
- Q [InputBatch + _prepare_inputs] 解释切入？ → A **数据流角度**：用具体数字例子（如 3 个请求各调度 [2,5,3] 个 token）跟着 req_indices → query_pos → positions → token_indices 的变换走一遍
- Q 项目内部晦涩标识符？ → A 首次出现需加一句「讲人话」的解释（沿用之前）

→ 给 reader 的落地建议：
- **主线用递进三段**：stage1 启动 warmup+CUDAGraph 捕获（warmup() → _dummy_run → _capture_cudagraphs，回答"为什么要 warmup"）→ stage2 混合 prefill+decode 批次执行（execute_model 全路径，_prepare_inputs 用 [2,5,3] 数据流示例，Dispatcher 选 PIECEWISE，回答"prefill/decode 为什么走不同路径"）→ stage3 纯 uniform decode 回放（CUDAGraph replay，Dispatcher 选 FULL，最简路径）。三段共用同一组请求上下文，递进建立全貌。
- **逐行深度覆盖**：六个技术点全部不熟，均需逐行核实调用栈，不可略过任何一个。
- **CUDAGraph 先讲动机**：在 stage1 开始前用 2-3 句讲清 kernel launch 开销 → 录制/回放思路，再进代码。
- **FULL vs PIECEWISE 用图示**：在 stage1 捕获阶段画出两种模式的边界图（FULL 整图含 attn vs PIECEWISE attn 在图外），让读者一目了然。
- **InputBatch/_prepare_inputs 用数据流**：stage2 讲 _prepare_inputs 时用具体数字（[2,5,3]）跟着 req_indices → query_pos → positions → token_indices → slot_mapping 变换走一遍。
- **两个使用疑问就地回答**：stage1 回答"为什么要 warmup"、stage2 回答"prefill/decode 路径差异"。
- 术语：Python 通用术语直接用；vLLM 内部标识符（如 BatchDescriptor、ForwardContext、InputBatch、slot_mapping、num_computed_tokens）首次出现点一句作用。

## 详细笔记

> 阅读会话记录：
> - 2026-08-28 session: `09reader1` — 递进三段主调用栈已全部核实并产出三行格式；覆盖 warmup/capture、execute_model 全路径、CUDAGraph replay

本章围绕 GPUModelRunner（`gpu_model_runner.py`，约 8000 行）展开。这个类是 Worker 和模型前向之间的"翻译层"——把调度器给出的 SchedulerOutput 翻译成 GPU 张量，管理 CUDAGraph 捕获/回放，最终调 `model(...)` 执行前向、再调 Sampler 采样。

按校准要求，笔记分三段递进：Stage 1 启动时 CUDAGraph 捕获（回答"为什么要 warmup"）、Stage 2 混合 prefill+decode 批次执行（execute_model 全路径）、Stage 3 纯 uniform decode 的 CUDAGraph 回放（最简路径）。三段共用同一组请求上下文。

---

**CUDAGraph 为什么需要？（Stage 1 前置知识）**

GPU 推理时每个算子（矩阵乘、attention、layernorm...）都要一次 kernel launch，launch 本身有 CPU 端开销（约几十微秒）。decode 阶段每步只算 1 个 token，算子本身极快但 launch 开销占比极高。CUDAGraph 的思路：第一次"录制"一遍完整的 kernel 序列（capture），之后每步只用一次 replay 指令重放整条序列，省掉逐个 launch 的开销。

**FULL vs PIECEWISE 模式图示**：

```
FULL 模式（整图录制，含 attention）：
┌──────────────────────────────────────┐
│  embed → layernorm → QKV → attention │  <-- attention 的 metadata 在录制时固定
│  → MLP → ... → lm_head               │      所以只能用于 uniform decode（每个请求
└──────────────────────────────────────┘      query_len 相同、batch 形状固定）

PIECEWISE 模式（分段录制，attention 在图外动态执行）：
┌─────────────────┐   ┌───────────┐   ┌──────────────┐
│ embed → QKV     │──>│ attention  │──>│ MLP → ...    │
│ (compiled graph)│   │ (eager/   │   │ (compiled    │
└─────────────────┘   │  dynamic) │   │  graph)      │
                      └───────────┘   └──────────────┘
   attention 在图外执行，metadata 每步可变 → 能处理混合 prefill+decode 批次
```

配置 `CUDAGraphMode.FULL_AND_PIECEWISE`（默认）时，两种模式的图都会在启动时被捕获。运行时由 CudagraphDispatcher 根据批次特征决定用哪种：uniform decode 用 FULL（最快），混合批次用 PIECEWISE，都不匹配则 fallback 到 NONE（eager）。

---

### 调用链 Stage 1：启动时 CUDAGraph 捕获（"为什么启动时有 Capturing CUDA graphs 进度条"）

从 `GPUWorker.compile_or_warm_up_model()` 进入，走到 `capture_model()` → `_capture_cudagraphs()` → `_warmup_and_capture()` → `_dummy_run()`。整条链是一路同步调用，无异步断点。

`_dummy_run` 是核心：它构造假输入（不含真实请求），跑一遍完整的模型前向。当 `cudagraph_runtime_mode != NONE` 时，torch.compile 的 CUDAGraph wrapper 会在这次前向中录制整条 kernel 序列。所以 warmup 做的事是：**先用 NONE 模式跑几遍让 GPU kernel 编译生效（JIT warmup），再用目标模式跑一遍完成录制（capture）**。

#### 源码调用栈（Stage 1）

```
入口：GPUWorker.compile_or_warm_up_model()            gpu_worker.py:680
│
├─ :707 _dummy_run(size, skip_eplb=True)               ← compile_sizes 的 warmup（非 CG 捕获）
├─ :714 kernel_warmup(self)                             ← attention kernel 预热
│
└─ :718 capture_model()                                 ← CUDAGraph 捕获入口
   capture_model                                        gpu_model_runner.py:6889（定义）
    │ :6907 set_cudagraph_capturing_enabled(True)
    │ :6946 with self._freeze_gc(), graph_capture(device=self.device):
    │
    │ :6954 self.cudagraph_dispatcher.get_capture_descs()
    │  └→ get_capture_descs                             cudagraph_dispatcher.py:326（定义）
    │       返回 [(PIECEWISE, [desc...]), (FULL, [desc...])]，按 PIECEWISE 在前、FULL 在后排列
    │
    │ :6955 self._capture_cudagraphs(batch_descriptors=batch_descs, ...)
    │  └→ _capture_cudagraphs                           gpu_model_runner.py:7043（定义）
    │       │ :7061 tqdm(batch_descriptors, desc="Capturing CUDA graphs (...)")  ← 进度条来源
    │       │
    │       │ :7086 self._warmup_and_capture(batch_desc, ...)     ← 每个 batch size 都走一遍
    │       │  └→ _warmup_and_capture                   gpu_model_runner.py:6995（定义）
    │       │       │
    │       │       │ --- warmup 阶段（mode=NONE，不录制，让 kernel JIT 编译生效）---
    │       │       │ :7010 self._dummy_run(desc.num_tokens, cudagraph_runtime_mode=NONE, ...)
    │       │       │  └→ _dummy_run                    gpu_model_runner.py:5905（定义）
    │       │       │       │ :6011 _determine_batch_execution_and_padding(...)
    │       │       │       │  └→ :4047 _is_uniform_decode(...)
    │       │       │       │  └→ :4080 dispatch_cudagraph(...)   ← 局部函数
    │       │       │       │      └→ :4071 self.cudagraph_dispatcher.dispatch(...)
    │       │       │       │         └→ dispatch        cudagraph_dispatcher.py:235（定义）
    │       │       │       │ :6070 _get_slot_mappings(...)
    │       │       │       │ :6143 _build_attention_metadata(...)  ← 仅 FULL 模式或 force_attention
    │       │       │       │ :6220 set_forward_context(attn_metadata, ..., cudagraph_runtime_mode=NONE)
    │       │       │       │  └→ set_forward_context    forward_context.py:260（定义）
    │       │       │       │      └→ :329 create_forward_context(...)
    │       │       │       │ :6231 self.model(input_ids=..., positions=..., ...)  ← 模型前向（eager）
    │       │       │
    │       │       │ --- capture 阶段（mode=FULL 或 PIECEWISE，真正录制 CUDAGraph）---
    │       │       │ :7031 self._dummy_run(desc.num_tokens, cudagraph_runtime_mode=目标模式,
    │       │       │                       is_graph_capturing=True)
    │       │       │  └→ _dummy_run（同上，但 cudagraph_runtime_mode 非 NONE）
    │       │       │       :6220 set_forward_context(..., cudagraph_runtime_mode=FULL/PIECEWISE)
    │       │       │       :6231 self.model(...)  ← CUDAGraph wrapper 在此截获并录制 kernel 序列
    │
    │ :6975 set_cudagraph_capturing_enabled(False)
    │ :6982 lock_workspace()
```

#### 三行格式（Stage 1）

```
① compile_or_warm_up_model：Worker 启动时的编译+CUDAGraph 入口
   gpu_worker.py:680 compile_or_warm_up_model → :707 _dummy_run → :714 kernel_warmup → :718 capture_model

② capture_model：CUDAGraph 捕获主控——冻结 GC、遍历所有 batch size、解锁后锁 workspace
   gpu_model_runner.py:6889 capture_model → :6954 cudagraph_dispatcher.get_capture_descs → :6955 _capture_cudagraphs
   ── BatchDescriptor：描述一个 batch 形状的值对象（num_tokens / num_reqs / uniform / has_lora），是 CUDAGraph 的查表 key

③ get_capture_descs：Dispatcher 返回所有需要捕获的 (模式, batch 描述列表)，PIECEWISE 在前 FULL 在后
   cudagraph_dispatcher.py:326 get_capture_descs → :341 按 num_tokens 降序排列
   ── CudagraphDispatcher：运行时根据 batch 特征选择 FULL/PIECEWISE/NONE 的分发器，cudagraph_keys 是唯一的合法图注册表

④ _capture_cudagraphs：遍历每个 BatchDescriptor，打印 "Capturing CUDA graphs" 进度条，逐个调 _warmup_and_capture
   gpu_model_runner.py:7043 _capture_cudagraphs → :7061 tqdm(batch_descriptors) → :7086 _warmup_and_capture

⑤ _warmup_and_capture：先 N 轮 warmup（mode=NONE 让 kernel JIT 编译），再 1 轮 capture（mode=目标模式录制图）
   gpu_model_runner.py:6995 _warmup_and_capture → :7010 _dummy_run(mode=NONE) → :7031 _dummy_run(mode=目标)
   ── warmup 次数由 compilation_config.cudagraph_num_of_warmups 控制；FULL 模式 warmup 时 force_attention=True 确保 attention kernel 也参与编译

⑥ _dummy_run：构造假输入跑一遍完整前向——核心是 _determine_batch_execution_and_padding + set_forward_context + self.model(...)
   gpu_model_runner.py:5905 _dummy_run → :6011 _determine_batch_execution_and_padding → :6070 _get_slot_mappings → :6143 _build_attention_metadata → :6220 set_forward_context → :6231 self.model(...)
   ── set_forward_context 内部：forward_context.py:260 set_forward_context → :329 create_forward_context → :229 ForwardContext(...)，构造后存入模块全局变量，模型各层通过 get_forward_context() 读取
```

---

### 调用链 Stage 2：混合 prefill+decode 批次执行（execute_model 全路径）

场景：3 个请求分别调度 [2, 5, 3] 个 token（请求 0 是 decode+1 spec token 共 2 token，请求 1 是 chunked prefill 5 token，请求 2 是 decode+2 spec token 共 3 token）。总共 10 个 token，max_query_len=5，不是 uniform decode → Dispatcher 选 PIECEWISE 模式。

从 `GPUWorker.execute_model()` 进入 `GPUModelRunner.execute_model()`，整条链是一路同步调用（与 Stage 1 共享 `_determine_batch_execution_and_padding` 等方法，但输入是真实 SchedulerOutput 而非 dummy）。

**_prepare_inputs 的数据流示例（[2, 5, 3] 个 token）**：

```
num_scheduled_tokens = [2, 5, 3]

req_indices = np.repeat([0,1,2], [2,5,3])
            = [0, 0, 1, 1, 1, 1, 1, 2, 2, 2]

cu_num_tokens = cumsum([2,5,3]) = [2, 7, 10]
query_pos     = [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]

positions = num_computed_tokens[req_indices] + query_pos
          假设 num_computed_tokens = [50, 0, 30]
          = [50, 51, 0, 1, 2, 3, 4, 30, 31, 32]

token_indices = positions + req_indices * max_model_len
              用于从 InputBatch.token_ids_cpu 的二维表（req x max_model_len）
              中一次性 gather 出所有 input_ids

slot_mapping  由 BlockTable.compute_slot_mapping 的 Triton kernel 计算：
              对每个 token，根据 positions 查 block_table 得到物理 KV cache slot
```

#### 源码调用栈（Stage 2）

```
入口：GPUWorker.execute_model(scheduler_output)       gpu_worker.py:1024
│ :1084 self.model_runner.execute_model(scheduler_output, intermediate_tensors)
│
└→ GPUModelRunner.execute_model                        gpu_model_runner.py:4259（定义）
    │
    │ ===== 阶段 A：preprocess（CPU 端，同步准备输入张量）=====
    │
    │ :4298 _update_states(scheduler_output)
    │  └→ _update_states                                :1233（定义）
    │       移除 finished_req_ids → 添加 new_reqs 到 self.requests + InputBatch
    │       → :1557 input_batch.condense()  → :1559 _may_reorder_batch()
    │       → :1561 input_batch.refresh_metadata()
    │       ── InputBatch：持久批次对象，维护 token_ids_cpu / num_computed_tokens_cpu / block_table 等
    │          连续多步中大部分请求相同，只做增量更新（添加/移除/压缩），避免每步重建
    │
    │ :4340 _prepare_inputs(scheduler_output, num_scheduled_tokens_np)
    │  └→ _prepare_inputs                               :2001（定义）
    │       │ :2020 input_batch.block_table.commit_block_table(num_reqs)  ← CPU→GPU 拷贝 block table
    │       │ :2024 req_indices = np.repeat(arange, num_scheduled_tokens)
    │       │ :2028 cu_num_tokens = _get_cumsum_and_arange(...)   ← 同时算出 query_pos
    │       │ :2034 positions_np = num_computed_tokens[req_indices] + query_pos
    │       │ :2052 token_indices = positions_np + req_indices * max_model_len
    │       │ :2060 torch.index_select(token_ids_cpu.flatten(), 0, token_indices, out=input_ids.cpu)
    │       │ :2114 query_start_loc.np[1:num_reqs+1] = cu_num_tokens   ← attention 要用的 CSR 偏移
    │       │ :2229 positions[:total] = num_computed_tokens[req_indices_gpu] + query_pos.gpu
    │       │ :2238 block_table.compute_slot_mapping(num_reqs, query_start_loc, positions)
    │       │  └→ compute_slot_mapping                  block_table.py:357（定义）
    │       │       └→ :364 block_table.compute_slot_mapping  → Triton kernel _compute_slot_mapping_kernel :379
    │       │       ── slot_mapping：每个 token 在物理 KV cache 中的写入位置，由 Triton kernel 根据 block_table + positions 计算
    │       │ :2245 _prepare_input_ids(...)              ← 将 input_ids.cpu 拷贝到 GPU
    │       │ :2280 logits_indices = query_start_loc[1:] - 1   ← 每个请求最后一个 token 的 index
    │       │ 返回 (logits_indices, spec_decode_metadata)
    │
    │ :4361 _determine_batch_execution_and_padding(...)
    │  └→ _determine_batch_execution_and_padding        :4025（定义）
    │       │ :4047 _is_uniform_decode(...)              ← max_query_len=5, 非 uniform → False
    │       │ :4080 dispatch_cudagraph(num_tokens_padded)
    │       │  └→ :4071 self.cudagraph_dispatcher.dispatch(uniform_decode=False, ...)
    │       │     └→ dispatch                           cudagraph_dispatcher.py:235（定义）
    │       │          :307 FULL keys 不含 non-uniform → 跳过
    │       │          :313 PIECEWISE keys 匹配（relaxed: num_reqs=None, uniform=False）→ 返回 PIECEWISE
    │       │ 返回 (PIECEWISE, batch_desc, should_ubatch, ...)
    │
    │ :4460 _get_slot_mappings(...)
    │  └→ _get_slot_mappings                            :4175（定义）
    │       :4227 按 kv_cache_group 构建 {gid: slot_mapping_tensor}
    │       :4232 按 layer_name 展开为 {layer_name: slot_mapping_tensor}
    │
    │ :4471 _build_attention_metadata(...)
    │  └→ _build_attention_metadata                     :2325（定义）
    │       为每个 attention group 的 metadata builder 调 build()，产出 PerLayerAttnMetadata
    │       ── PerLayerAttnMetadata：Dict[layer_name, AttentionMetadata]，每层 attention 的运行时参数
    │
    │ :4494 _preprocess(scheduler_output, num_tokens_padded, ...)
    │  └→ _preprocess                                   :3585（定义）
    │       文本模型简单路径 :3693 input_ids = self.input_ids.gpu[:num_input_tokens]
    │       :3702 positions = self.positions[:num_input_tokens]
    │       返回 (input_ids, None, positions, None, model_kwargs, None)
    │
    │ ===== 阶段 B：model forward（GPU 端）=====
    │
    │ :4518 set_forward_context(attn_metadata, ..., cudagraph_runtime_mode=PIECEWISE, ...)
    │  └→ set_forward_context                           forward_context.py:260（定义）
    │       :329 create_forward_context(...)             ← 构建 ForwardContext 并设为全局变量
    │
    │ :4535 _model_forward(input_ids, positions, ...)
    │  └→ _model_forward                                :3927（定义）
    │       :3951 self.model(input_ids=..., positions=..., ...)
    │       ── PIECEWISE 模式下，torch.compile wrapper 会分段回放已捕获的 CUDAGraph，
    │          attention 层在图外 eager 执行（所以 attn_metadata 可以每步变化）
    │
    │ ===== 阶段 C：postprocess（采样 + 输出）=====
    │
    │ :4549 hidden_states = model_output
    │ :4569 sample_hidden_states = hidden_states[logits_indices]
    │ :4570 logits = self.model.compute_logits(sample_hidden_states)
    │ :4601 self.execute_model_state = ExecuteModelState(...)    ← 暂存状态，等 sample_tokens 调用
    │ 返回 None（表示"请接着调 sample_tokens"）
    │
    │ ╌╌ 等外层调用 sample_tokens() ╌╌
    │
    │ sample_tokens(grammar_output)                     :4638（定义）
    │  │ :4674 sampler_output = self._sample(logits, spec_decode_metadata)
    │  │  └→ _sample                                    :3732（定义）
    │  │       :3743 self.sampler(logits=logits, sampling_metadata=...)
    │  │       ── Sampler：根据 temperature / top_p / top_k 等参数采样下一个 token
    │  │ :4676 _update_states_after_model_execute(sampled_token_ids, scheduler_output)
    │  │ 返回 ModelRunnerOutput（sampled_token_ids, logprobs, ...）
```

#### 三行格式（Stage 2）

```
① execute_model：模型前向执行的总入口，接收 SchedulerOutput，返回 None（暂存状态等 sample_tokens）
   gpu_worker.py:1084 model_runner.execute_model → gpu_model_runner.py:4259 execute_model

② _update_states：根据 SchedulerOutput 增量更新 InputBatch——移除已完成请求、添加新请求、压缩空洞、刷新元数据
   gpu_model_runner.py:4298 _update_states → :1244 移除 finished → :1307 添加 new_reqs → :1557 condense → :1561 refresh_metadata
   ── InputBatch（gpu_input_batch.py）：持久批次对象，跨步复用；维护 token_ids_cpu[req_idx, pos]、num_computed_tokens_cpu、block_table 等 CPU 端二维表

③ _prepare_inputs：从 InputBatch 构建本步 GPU 输入张量——req_indices / query_pos / positions / token_indices / slot_mapping / logits_indices
   gpu_model_runner.py:4340 _prepare_inputs → :2024 req_indices → :2028 _get_cumsum_and_arange → :2052 token_indices → :2060 index_select → :2238 compute_slot_mapping
   ── slot_mapping：每个 token 在物理 KV cache 中的写入位置，由 block_table.py:379 Triton kernel 根据 block_table + positions 计算

④ _determine_batch_execution_and_padding：判断 uniform decode、调 Dispatcher 选 CUDAGraph 模式、对齐 padding
   gpu_model_runner.py:4361 _determine_batch_execution_and_padding → :4047 _is_uniform_decode → :4080 dispatch_cudagraph → :4071 cudagraph_dispatcher.dispatch
   ── 混合批次 max_query_len > 1 且 num_tokens != query_len * num_reqs → uniform=False → FULL 不匹配 → 走 PIECEWISE

⑤ dispatch（CudagraphDispatcher）：按 FULL → PIECEWISE → NONE 优先级查表，返回匹配的 (mode, BatchDescriptor)
   cudagraph_dispatcher.py:235 dispatch → :303 _create_padded_batch_descriptor → :307 查 FULL keys → :313 查 PIECEWISE keys
   ── CUDAGraphMode 枚举三值：FULL=整图含 attention，形状固定只用于 uniform decode；PIECEWISE=attention 在图外动态执行，能处理变长混合批次；NONE=不用图，eager 执行

⑥ _build_attention_metadata：为每个 attention group 构建 PerLayerAttnMetadata（Dict[layer_name, AttentionMetadata]）
   gpu_model_runner.py:4471 _build_attention_metadata → :2325 定义 → 遍历 attn_groups 调 builder.build()

⑦ _preprocess：准备最终送入模型的 input_ids / positions / inputs_embeds（多模态走 embed_input_ids 替换路径，纯文本直接切片）
   gpu_model_runner.py:4494 _preprocess → :3585 定义 → :3693 input_ids = self.input_ids.gpu[:n]

⑧ set_forward_context + _model_forward：设置全局 ForwardContext 后调 self.model(...)；PIECEWISE 模式下 attention 在 CUDAGraph 外 eager 执行
   gpu_model_runner.py:4518 set_forward_context → forward_context.py:329 create_forward_context → gpu_model_runner.py:4535 _model_forward → :3951 self.model(...)

⑨ compute_logits + sample_tokens：取 logits_indices 位置的 hidden_states → compute_logits → _sample → Sampler 采样
   gpu_model_runner.py:4569 hidden_states[logits_indices] → :4570 model.compute_logits → :4674 _sample → :3743 self.sampler(logits, sampling_metadata)
   ── logits_indices = query_start_loc[1:] - 1，即每个请求最后一个 token 的位置（只有该位置需要采样）
```

---

### 调用链 Stage 3：纯 uniform decode 的 CUDAGraph 回放（最简路径）

场景：同一组 3 个请求全部进入 decode 阶段，各调度 1 个 token（num_scheduled_tokens = [1, 1, 1]，共 3 token）。max_query_len=1 = uniform_decode_query_len，且 3 = 1 * 3 → uniform decode 成立 → Dispatcher 选 FULL 模式。

与 Stage 2 共享 execute_model 的完整路径，关键差异在 `_determine_batch_execution_and_padding` 和 `_build_attention_metadata`：

- `_is_uniform_decode` 返回 True → dispatch 查到 FULL key → 返回 FULL 模式
- `_build_attention_metadata` 中 `pad_attn=True`（FULL 模式需要 padded attention metadata）
- `set_forward_context` 中 `cudagraph_runtime_mode=FULL` → `self.model(...)` 时 CUDAGraph wrapper 直接整图 replay（一次 launch 完成所有 kernel），不走 eager attention

#### 源码调用栈（Stage 3）

```
入口：GPUModelRunner.execute_model(scheduler_output)  gpu_model_runner.py:4259
│
│ （省略 _update_states 和 _prepare_inputs，与 Stage 2 结构相同）
│
│ :4361 _determine_batch_execution_and_padding(num_tokens=3, num_reqs=3, max_num_scheduled_tokens=1)
│  └→ :4047 _is_uniform_decode(max_num_scheduled_tokens=1, uniform_decode_query_len=1,
│                               num_tokens=3, num_reqs=3) → True
│  └→ :4080 dispatch_cudagraph(num_tokens_padded, disable_full=False)
│     └→ :4071 cudagraph_dispatcher.dispatch(uniform_decode=True, ...)
│        └→ dispatch                                    cudagraph_dispatcher.py:235
│             :302 normalized_uniform = True（separate_routine）
│             :303 _create_padded_batch_descriptor(num_tokens, uniform_decode=True, ...)
│              └→ :144 num_reqs = num_tokens_padded // uniform_decode_query_len
│             :307 FULL keys 中找到匹配 → 返回 (FULL, batch_desc)
│
│ :4411 pad_attn = (cudagraph_mode == FULL) → True
│ :4471 _build_attention_metadata(..., num_tokens_padded=padded, ...)
│       ── FULL 模式下 attn_metadata 包含 padded 维度，与 capture 时一致
│
│ :4518 set_forward_context(..., cudagraph_runtime_mode=FULL, batch_descriptor=batch_desc)
│ :4535 _model_forward(...)
│  └→ :3951 self.model(...)
│     ── FULL 模式：CUDAGraph wrapper 发现 batch_descriptor 匹配已捕获的图 →
│        直接 cudaGraphLaunch() 整图重放，所有 kernel（含 attention）一次 launch 完成
│
│ :4569 sample_hidden_states = hidden_states[logits_indices]
│ :4570 logits = model.compute_logits(sample_hidden_states)
│ 后续 sample_tokens 与 Stage 2 相同
```

#### 三行格式（Stage 3）

```
① _is_uniform_decode → True：max_query_len == uniform_decode_query_len == 1 且 num_tokens == 1 * num_reqs
   gpu_model_runner.py:4047 _is_uniform_decode(max=1, query_len=1, tokens=3, reqs=3) → True

② dispatch → FULL：uniform=True 时 Dispatcher 构造 uniform BatchDescriptor 并在 FULL keys 中命中
   cudagraph_dispatcher.py:302 normalized_uniform=True → :303 _create_padded_batch_descriptor(uniform=True) → :307 FULL keys 匹配 → 返回 FULL
   ── FULL 模式的 BatchDescriptor 包含 num_reqs（= num_tokens / query_len），与 capture 时严格对齐

③ pad_attn=True → _build_attention_metadata 使用 padded 维度：FULL replay 读取 capture 时的 metadata 缓冲区，必须维度一致
   gpu_model_runner.py:4411 pad_attn=True → :4471 _build_attention_metadata(num_tokens_padded=padded)

④ FULL CUDAGraph replay：set_forward_context(mode=FULL) → self.model(...) → CUDAGraph wrapper 整图重放
   gpu_model_runner.py:4518 set_forward_context(mode=FULL) → :4535 _model_forward → :3951 self.model(...)
   ── 与 Stage 2 PIECEWISE 的区别：FULL 模式下 attention 也在图内，一次 cudaGraphLaunch 完成全部 kernel；但 attn_metadata 固定于 capture 时的形状，因此只能用于 uniform decode
```

## 关键问题回答

**1. `execute_model()` 的完整流程？**

`execute_model` 只到 `compute_logits` 就返回 `None`，采样在随后的 `sample_tokens` 中完成（async scheduling 的两步拆分）。完整路径：`execute_model` → `_update_states`（更新 InputBatch）→ `_prepare_inputs`（构建 GPU 张量）→ `_determine_batch_execution_and_padding`（Dispatcher 选 CG 模式 + padding）→ `_build_attention_metadata` → `set_forward_context` → `self.model(...)` → `compute_logits` → 暂存到 `execute_model_state` → 返回 None；外层调 `sample_tokens` → `_sample` → `self.sampler(logits)` → 返回 `ModelRunnerOutput`。

**2. 输入张量如何从 InputBatch 准备？prefill 和 decode 有何不同？**

`_prepare_inputs` 从 InputBatch 的 CPU 数组中，按 `num_scheduled_tokens`（每请求本步调度的 token 数）拼出：`req_indices`（每 token 属哪个请求）→ `query_pos`（请求内偏移）→ `positions`（= num_computed_tokens + query_pos，绝对位置）→ `token_indices`（从 token_ids 二维数组索引）→ `slot_mapping`（经 BlockTable 映射到物理 KV slot）。prefill 每请求调度多个 token（如 512），decode 每请求只调度 1 个 token；差异体现在 `num_scheduled_tokens` 数组的值，`_prepare_inputs` 本身逻辑统一。

**3. CUDAGraph 的捕获时机？`_dummy_run()` 如何模拟？**

服务启动时 `GPUWorker.compile_or_warm_up_model` → `capture_model` → `_capture_cudagraphs`，对每个预设 batch size 调 `_warmup_and_capture`：先 N 轮 `_dummy_run(mode=NONE)` 让 Triton/CUDA kernel JIT 编译，再 1 轮 `_dummy_run(mode=目标模式)` 在 CUDAGraph 录制状态下跑前向。`_dummy_run` 构造全零假 input_ids/positions，走与 `execute_model` 相同的 `_determine_batch_execution_and_padding` → `set_forward_context` → `self.model(...)` 路径，确保捕获到的 kernel 序列与真实推理一致。

**4. CudagraphDispatcher 如何选择运行模式？**

`dispatch` 接收 `num_tokens` 和 `uniform_decode`（由 `_is_uniform_decode` 预判）。先将 `num_tokens` padding 到最近的 capture size，构造 `BatchDescriptor`，然后按 FULL → PIECEWISE → NONE 优先级查表：uniform decode 时先查 FULL keys（命中则整图回放）；否则查 PIECEWISE keys（relaxed 匹配，只看 num_tokens）；都不命中或超过 max_capture_size 则返回 NONE（eager 执行）。

**5. 为什么近 8000 行？职责边界在哪？**

GPUModelRunner 承担了模型前向执行路径上的几乎所有职责：输入准备（`_prepare_inputs`、InputBatch 管理）、CUDAGraph 管理（`_dummy_run`、`_capture_cudagraphs`、warmup）、attention metadata 构建、多模态编码器执行、speculative decode（draft 提议 + rejection sampling ~1500 行）、LoRA 热加载、micro-batching/DBO、采样、PP 通信。这些逻辑都在同一个热路径上且共享大量状态（InputBatch、kv_caches、attn_groups），拆成多文件会增加跨文件状态传递的开销和复杂度，所以集中在一个类里。

## 反馈给规划Agent

- [ ] gpu_model_runner.py 约 8000 行，职责过于集中（输入准备 + CUDAGraph 管理 + 多模态编码 + speculative decode + LoRA + 微批处理 + 各种采样逻辑）。建议在章节设计上考虑拆分：核心 execute_model 路径作为本章重点，speculative decode 相关（propose_draft_token_ids, rejection_sampler 等约 1500 行）可独立成章或归入 speculative decode 专题
- [ ] `_build_attention_metadata` 的内部逻辑（遍历 attn_groups、调用各 backend 的 builder.build()）是连接本章与第10章（Attention Backend）的关键桥梁，建议在第10章骨架中明确标注此入口
- [ ] `_dummy_run` 和 `execute_model` 共享大量结构（_determine_batch_execution_and_padding / set_forward_context / self.model(...)），但参数组合不同。本章笔记已通过 Stage 1 和 Stage 2 对比了两条路径，但 `_dummy_run` 内部为 profile / warmup / capture 三种用途的分支差异（is_profile / force_attention / is_graph_capturing）较多，如需深入 profiling 流程可能需要额外篇幅
