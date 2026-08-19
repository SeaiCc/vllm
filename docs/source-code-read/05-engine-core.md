# 第5章：Engine Core 调度核心

> 一句话：Engine Core 是 V1 架构的心脏，运行一个 busy loop 持续调度请求、管理 KV Cache、协调 GPU Worker 执行，本章深入其主循环的每一步。

## 涉及文件

| 文件 | 行数 | 职责 |
|------|------|------|
| `vllm/v1/engine/core.py` | ~2479 | EngineCore：主循环、调度、与 Worker 的交互 |
| `vllm/v1/engine/core_client.py` | ~1874 | EngineCoreClient：API Server 与 EngineCore 的 ZMQ 通信 |
| `vllm/v1/engine/async_llm.py` | ~1154 | AsyncLLM：异步引擎包装，驱动 EngineCore 并处理输出流 |
| `vllm/v1/engine/output_processor.py` | ~836 | OutputProcessor：将模型输出转换为 RequestOutput |
| `vllm/v1/engine/input_processor.py` | ~500 | InputProcessor：请求预处理（tokenize、校验） |
| `vllm/v1/engine/detokenizer.py` | ~362 | Detokenizer：增量 detokenize，支持流式输出 |
| `vllm/v1/executor/abstract.py` | ~380 | Executor 抽象基类：`execute_model` 通过 `collective_rpc` 分派到 Worker |

## 关键问题（带着这些问题读）

1. EngineCore 的主循环（`run_busy_loop`）每一轮做了哪些事？调度 → 执行 → 输出的具体步骤？
2. Scheduler 的调度策略是什么？如何决定哪些请求进入 prefill、哪些继续 decode？
3. API Server 进程与 Engine Core 进程之间通过 ZMQ 传递了哪些消息类型？序列化方式？
4. Engine Core 如何处理请求取消（abort）和超时？
5. 多 Engine Core（DP > 1）场景下，Coordinator 如何分配请求？

## 调用链概览

```
EngineCore.run_busy_loop():
  while True:
    1. 从 ZMQ socket 接收新请求 / 取消信号
    2. Scheduler.schedule() → 决定本步要处理的请求集合
       → 分配 KV Cache slots (调用 KVCacheManager)
    3. Executor.execute_model(scheduled_requests)
       → Worker.execute_model() → GPU forward pass
    4. 处理模型输出 → 更新请求状态
    5. 通过 ZMQ socket 发送输出给 API Server
```

## 官方文档参考

- `docs/design/arch_overview.md` — V1 Process Architecture、Engine Core Process
- `docs/design/arch_overview.md` — LLM Engine 一节

## 详细笔记

> 阅读会话记录：
> - 2026-08-19 session: `engine-core-step` — 已核实"EngineCore busy loop 收到一条 ADD 请求后执行一次 step"主调用栈并产出三行格式

### 调用链：busy loop 收到 ADD 请求 → schedule → execute_model → update_from_output

案例：API Server 通过 ZMQ 发来一条 `ADD` 请求，EngineCoreProc 的 input 线程收到并反序列化后推入 `input_queue`；主线程 `run_busy_loop` 消费该队列，将请求加入 Scheduler，然后执行一次 `step()`——调度、GPU 推理、处理输出——最终把 `EngineCoreOutputs` 放入 `output_queue`，由 output 线程通过 ZMQ 发回 API Server。

整条链从 `run_busy_loop` 入口一路调到 `Scheduler.update_from_output` 返回，中间无异步断裂。input/output 线程与主循环之间通过 `queue.Queue` 连接，属于线程间生产者-消费者关系，不是函数调用。

#### 源码调用栈（原始链路，贴着嵌套结构）

```
╌╌ input 线程（process_input_sockets）╌╌
process_input_sockets                                   core.py:1639（定义）
 │ :1699 recv_multipart → :1705 解析 request_type
 │ :1710 ADD 分支：decode → :1712 preprocess_add_request
 └→ preprocess_add_request                              core.py:965（定义）
      │ :979 Request.from_engine_core_request()
      └→ :1735 input_queue.put_nowait((request_type, request))
         ╌╌ 线程边界：input_queue ╌╌

╌╌ 主线程 busy loop ╌╌
入口：EngineCoreProc.run_busy_loop()                    core.py:1372
│
├→ _process_input_queue()                               core.py:1376 调用 → :1398 定义
│   │  :1414 input_queue.get(block=block)
│   └→ _handle_client_request(type, request)            core.py:1415 调用 → :1501 定义
│        │  :1508 ADD 分支
│        └→ add_request(req, request_wave)              core.py:1512 调用 → :435 定义
│             └→ scheduler.add_request(request)         core.py:475 调用
│                  └→ Scheduler.add_request             scheduler.py:2219（定义）
│                       :2236 _enqueue_waiting_request(request)
│                       :2237 requests[request_id] = request
│
├→ _process_engine_step()                               core.py:1380 调用 → :1429 定义
│   │  :1433 step_fn()  — 默认指向 step()
│   │
│   ├→ step()                                           core.py:580（定义）
│   │   │
│   │   ├→ scheduler.schedule()                         core.py:591 调用
│   │   │    └→ Scheduler.schedule                      scheduler.py:426（定义）
│   │   │         :462 kv_cache_manager.new_step_starts()
│   │   │         :472 遍历 running 队列，为每个 request 分配 token budget
│   │   │         :565   kv_cache_manager.allocate_slots(request, num_new_tokens)
│   │   │         :678 遍历 waiting 队列，调度新请求
│   │   │         :968   kv_cache_manager.allocate_slots(request, ...)
│   │   │         :1050  running.append(request)
│   │   │         :1203 构造 SchedulerOutput(...)
│   │   │
│   │   ├→ model_executor.execute_model(sched_out)      core.py:592 调用
│   │   │    └→ Executor.execute_model                  abstract.py:221（定义）
│   │   │         :224 collective_rpc("execute_model", args=(scheduler_output,))
│   │   │
│   │   ├→ scheduler.get_grammar_bitmask(sched_out)     core.py:593 调用
│   │   │    └→ Scheduler.get_grammar_bitmask           scheduler.py:1641（定义）
│   │   │
│   │   ├→ future.result()                              core.py:598  ← 阻塞等待 GPU 执行完成
│   │   │   （若返回 None）
│   │   │   └→ model_executor.sample_tokens(grammar)    core.py:600 调用
│   │   │
│   │   ├→ _process_aborts_queue()                      core.py:604 调用 → :737 定义
│   │   │
│   │   └→ scheduler.update_from_output(sched_out, mo)  core.py:605 调用
│   │        └→ Scheduler.update_from_output            scheduler.py:1665（定义）
│   │             :1728 遍历 num_scheduled_tokens
│   │             :1804   _update_request_with_output(request, new_token_ids)
│   │             :2113     check_stop(request, max_model_len)
│   │             :1930   outputs[client_index].append(EngineCoreOutput(...))
│   │             :2020 构造 engine_core_outputs dict
│   │
│   ├→ output_queue.put_nowait(output)                  core.py:1436  ← 每个 client_index 一条
│   │    ╌╌ 线程边界：output_queue ╌╌
│   │
│   └→ post_step(model_executed)                        core.py:1438 调用 → :612 定义
│        :616 check_for_draft_tokens → take_draft_token_ids()
│
└→ （循环回 _process_input_queue）
```

#### 三行格式（每步：做什么 / 调用链 / 补充）

```
① run_busy_loop：主循环入口，while 循环体内先消费输入、再执行一步
   vllm/v1/engine/core.py:1372 run_busy_loop → :1376 _process_input_queue → :1380 _process_engine_step

② _process_input_queue：阻塞等待 input_queue 有请求，逐条分派给 _handle_client_request
   core.py:1398 _process_input_queue → :1414 input_queue.get → :1415 _handle_client_request
   ── input_queue 由 input 线程填充（process_input_sockets :1735 put_nowait）

③ _handle_client_request → add_request：ADD 分支，将 Request 加入 Scheduler.waiting 队列
   core.py:1508 ADD 分支 → :1512 add_request → :475 scheduler.add_request
   ── scheduler.py:2236 _enqueue_waiting_request 将 request 放入 waiting 优先队列

④ _process_engine_step → step：调度 + 执行 + 处理输出的三步核心
   core.py:1429 _process_engine_step → :1433 step_fn() → step() :580

⑤ scheduler.schedule：统一调度 running + waiting 队列，分配 KV Cache blocks，构造 SchedulerOutput
   core.py:591 scheduler.schedule → scheduler.py:426 schedule
   ── :472 先遍历 running 分配 token budget 和 KV slots（:565 allocate_slots）；:678 再调度 WAITING类型 请求（:968 allocate_slots → :1050 append 到 running）；:1203 构造 SchedulerOutput

⑥ executor.execute_model：将 SchedulerOutput 通过 collective_rpc 发给 Worker 执行 GPU forward pass
   core.py:592 model_executor.execute_model → abstract.py:224 collective_rpc("execute_model")
   ── non_block=True 返回 Future；:598 future.result() 阻塞等 GPU 完成

⑦ scheduler.update_from_output：消费 ModelRunnerOutput，逐请求追加 token、检查停止、构造 EngineCoreOutput
   core.py:605 scheduler.update_from_output → scheduler.py:1665 update_from_output
   ── :1804 _update_request_with_output → :2113 check_stop；:1930 构造  EngineCoreOutput 按 client_index 分组；:2020 打包为 dict[int, EngineCoreOutputs]

⑧ output_queue.put_nowait：将输出推入 output_queue，由 output 线程 (process_output_sockets) 通过 ZMQ PUSH 发回 API Server
   core.py:1436 output_queue.put_nowait(output)
   ── output 线程 :1773 output_queue.get → :1796 encoder.encode_into → :1797 send_multipart

⑨ post_step：如有 speculative decoding，取回 draft_token_ids 更新到 Scheduler
   core.py:1438 post_step → :612 定义 → :617 model_executor.take_draft_token_ids
   ── take_draft_token_ids() 只是取回上一轮 speculative decoding 中 draft model 已经生成好的投机 token，然后通过 update_draft_token_ids 在 scheduler 里进行标注，方便下次调度
```

#### EngineCoreProc 三线程架构

```
__init__ 启动两个后台线程：
  ├─ input 线程:  process_input_sockets  :1696
  │    recv_multipart → 反序列化 → input_queue.put
  └─ output 线程: process_output_sockets :1772
       output_queue.get → 序列化 → send_multipart

run_busy_loop :1374（主线程循环）：
  ├─ _process_input_queue:  input_queue → scheduler.add_request :475
  └─ _process_engine_step:  scheduler.schedule :591 → executor.execute_model → output_queue
```

**外部通信**：ZMQ socket 收发（:1699 recv_multipart / :1820 send_multipart）
**内部衔接**：input_queue / output_queue（线程间）+ scheduler（调度状态）

#### Scheduler.schedule 逻辑

| 行范围 | 主要逻辑 |
|---|---|
| :426-468 | 初始化：token_budget、encoder budget、spec decode 等局部变量，kv_cache_manager.new_step_starts() |
| :472-501 | RUNNING 前置检查：异步已达 max_tokens / PP 间隔未到 / DP prefill 节流 → continue 跳过 |
| :503-542 | RUNNING 计算 num_new_tokens：基础值 + long prefill 截断 + budget 裁剪 + max_model_len 裁剪 + encoder 调度 + Mamba 对齐 |
| :563-620 | RUNNING 分配 KV blocks：allocate_slots，失败则 preempt 最低优先级请求腾出空间 |
| :626-675 | RUNNING 登记：记录 scheduled_running_reqs、扣减 budget、处理 spec decode / encoder cache |
| :678-706 | WAITING 前置检查：有 preemption 则跳过整段；blocked 状态 / stale output / LoRA 超限 → continue |
| :740-854 | WAITING prefix cache 查询：get_computed_blocks 获取本地缓存命中 + KVConnector 获取远程缓存命中 |
| :861-938 | WAITING 计算 num_new_tokens：async KV load / DP 节流 / chunked prefill / spec decode padding / encoder 调度 / Mamba 对齐 |
| :968-989 | WAITING 分配 KV blocks：allocate_slots，失败则 break 停止调度 |
| :1050-1096 | WAITING 登记：append 到 running、记录状态、扣减 budget、处理 encoder cache、回收 skipped 队列 |
| :1103-1114 | 断言校验：total tokens ≤ max、running ≤ max、scheduled ≤ running |
| :1126-1202 | 构造辅助数据：NewRequestData、CachedRequestData、CoW block copies、dynamic spec K |
| :1203-1248 | 构造并返回 SchedulerOutput |

#### Scheduler.schedule 同步调度 调度 RUNNING 和 WAITING
1. 共享资源竞争：RUNNING 和 WAITING 争的是同一份 token_budget 和 KV cache blocks。WAITING 阶段用的是 RUNNING 阶段 剩余 的预算，必须先算完 RUNNING 才知道还剩多少。
2. 产出是一个 SchedulerOutput：一次 schedule() 对应一次 GPU forward pass。RUNNING 的 decode tokens 和 WAITING 的 prefill tokens 要打包进同一个 SchedulerOutput，交给 executor 一次算完（chunked prefill 的核心思想就是 decode 和 prefill 混在一个 batch 里）。
3. 调度本身极轻量：整个 schedule() 都是 CPU 上的队列遍历 + 整数运算 + block 分配，对比 executor.execute_model() 的 GPU forward pass（毫秒到几十毫秒级），调度开销可以忽略。真正的异步设计在 executor 那一层——execute_model 返回 Future，调度线程不阻塞等 GPU。


#### EngineCoreRequestType 各个值的意义

定义于 `vllm/v1/engine/__init__.py:263`，值为 hex 字节串，可直接通过 ZMQ 发送无需额外编码。

| 枚举值 | 含义 |
|---|---|
| `ADD` | 新增推理请求，调用 `add_request` 进入 scheduler（:1508） |
| `ABORT` | 取消请求，调用 `abort_requests` 从 scheduler 移除（:1513） |
| `UTILITY` | 通用 RPC 调用（如 get_model_config），反射调用 EngineCore 方法（:1515） |
| `START_DP_WAVE` | DP 场景通知 engine 开始新一轮调度波次，唤醒空闲 engine（:2052 子类处理） |
| `EXECUTOR_FAILED` | 内部哨兵，executor 异常时注入 input_queue，主循环收到后 raise 终止（:1529） |
| `WAKEUP` | 内部哨兵，shutdown 时唤醒阻塞在 `input_queue.get()` 的主循环（:1506） |

#### 遗留问题
2. **调度策略**：不区分 prefill/decode 阶段，统一看 `num_computed_tokens` 与 `num_tokens_with_spec` 的差值。先调度 RUNNING（已持有 KV cache），剩余 budget 再调度 WAITING。详见上方 Scheduler.schedule 逻辑表格。
3. **ZMQ 消息类型与序列化**：输入侧消息类型见 EngineCoreRequestType 表格；输出侧为 `EngineCoreOutputs`。序列化均使用 `msgspec.msgpack`（:1710 decode / :1796 encode_into）。
4. **请求取消**：客户端发 ABORT → `abort_requests`（:481）→ `scheduler.finish_requests(ids, FINISHED_ABORTED)`，直接从调度队列移除。
5. **DP Coordinator**（`coordinator.py:23`）：收集各 engine 的 waiting/running 队列长度发布给前端做负载均衡；管理全局 request wave 编号，引擎空闲时通过 `START_DP_WAVE` 唤醒。


## 反馈给规划Agent

- [x] 骨架文件涉及文件列表中 `vllm/v1/core/sched/scheduler.py` 未列出，但 `schedule()` 和 `update_from_output()` 是 step 主链的核心调用目标，建议补入或在第6章单独覆盖 → **已处理：新增第6章 Scheduler 调度策略，Scheduler 核心代码独立成章**
- [x] `vllm/v1/executor/abstract.py` 也未列出，但 `execute_model` 通过它分派到 Worker，建议补入涉及文件 → **已处理：已加入涉及文件表**
- [x] 本章与"Scheduler 调度策略"（关键问题2）的深度分析可能需要单独一章，因为 `schedule()` 方法体超过800行，包含 running 调度、waiting 调度、KV Cache 分配、preemption、encoder 调度等多个子流程 → **已处理：新增第6章覆盖**
- [x] 建议新增一章专门覆盖 Scheduler 调度策略与 continuous batching：`schedule()` 内部的 RUNNING/WAITING 两阶段调度、token budget 分配、chunked prefill、preemption 策略、DP prefill balancing 等，当前规划中无独立章节覆盖这些内容 → **已处理：新增第6章，原第6-15章编号顺延为第7-16章**
