# 第6章：Scheduler 调度策略

> 一句话：Scheduler 是 continuous batching 的决策中心，每步统一调度 RUNNING（decode）和 WAITING（prefill）请求，分配 token budget 和 KV Cache blocks，支持 chunked prefill、preemption 和 DP 负载均衡。

## 涉及文件

| 文件 | 行数 | 职责 |
|------|------|------|
| `vllm/v1/core/sched/scheduler.py` | ~2921 | Scheduler 核心：`schedule()` 两阶段调度、`update_from_output()` 状态更新 |
| `vllm/v1/core/sched/output.py` | ~291 | SchedulerOutput：调度结果数据结构，传递给 Executor |
| `vllm/v1/core/sched/interface.py` | ~262 | SchedulerInterface：Scheduler 抽象接口定义 |
| `vllm/v1/core/sched/request_queue.py` | ~208 | RequestQueue：WAITING 请求的优先队列管理 |
| `vllm/v1/core/sched/utils.py` | ~130 | 调度工具函数：check_stop、priority 计算等 |
| `vllm/config/scheduler.py` | ~285 | SchedulerConfig：max_num_seqs、chunked prefill 等调度参数 |

## 前置章节

- 第 5 章（Engine Core）：Scheduler 在 EngineCore.step() 主循环中被调用，需先理解整体架构
- 第 7 章（KV Cache 管理）：`schedule()` 内部频繁调用 `kv_cache_manager.allocate_slots()` 分配显存

## 关键问题（带着这些问题读）

1. `schedule()` 的 RUNNING 阶段和 WAITING 阶段分别做什么？为什么必须先调度 RUNNING 再调度 WAITING？
2. Token budget 是如何分配的？RUNNING 的 decode tokens 和 WAITING 的 prefill tokens 如何共享同一份预算？
3. Chunked prefill 如何工作？一个长 prompt 的 prefill 是怎样被分成多步完成的？长 prefill 截断发生在哪一行？
4. Preemption 策略是什么？当 KV Cache 不足时，哪些请求会被抢占？抢占后的请求如何恢复？
5. DP prefill balancing 是什么？在数据并行场景下如何避免某个 rank 的 prefill 量过大？

## 调用链概览

```
EngineCore.step():
  → scheduler.schedule()                          # 每步调度一次
      │
      ├── RUNNING 阶段（:472-675）
      │   for request in running_queue:
      │     1. 前置检查：是否已完成、PP 间隔、DP 节流
      │     2. 计算 num_new_tokens（decode=1, 或 long prefill 截断）
      │     3. kv_cache_manager.allocate_slots()
      │        → 失败则 preempt 低优先级请求
      │     4. 扣减 token_budget
      │
      ├── WAITING 阶段（:678-1096）
      │   for request in waiting_queue (优先级排序):
      │     1. 前置检查：blocked / LoRA 超限 / 有 preemption 则跳过
      │     2. prefix cache 查询 → get_computed_blocks
      │     3. 计算 num_new_tokens（chunked prefill 截断）
      │     4. kv_cache_manager.allocate_slots()
      │        → 失败则 break 停止调度新请求
      │     5. 移入 running_queue，扣减 budget
      │
      └── 构造 SchedulerOutput（:1203）
          → 返回给 Executor.execute_model()

  → executor.execute_model(scheduler_output)       # GPU 执行
  → scheduler.update_from_output(sched_out, model_output)  # 更新状态
      │
      ├── 遍历每个已调度请求
      │   1. 追加生成的 token 到 request
      │   2. check_stop() 检查停止条件
      │   3. 构造 EngineCoreOutput
      │
      └── 返回 EngineCoreOutputs（按 client_index 分组）
```

## Scheduler.schedule() 内部结构速查

| 行范围 | 子阶段 | 逻辑 |
|--------|--------|------|
| :426-468 | 初始化 | token_budget / encoder budget / spec decode 变量 |
| :472-501 | RUNNING 前置检查 | max_tokens 到达 / PP 间隔 / DP 节流 |
| :503-542 | RUNNING num_new_tokens | 基础值 + long prefill 截断 + budget 裁剪 |
| :563-620 | RUNNING KV 分配 | allocate_slots，失败则 preempt |
| :626-675 | RUNNING 登记 | 记录 scheduled_reqs，扣减 budget |
| :678-706 | WAITING 前置检查 | preemption 发生则跳过 / blocked / LoRA 超限 |
| :740-854 | WAITING prefix cache | get_computed_blocks + KVConnector 远程缓存 |
| :861-938 | WAITING num_new_tokens | chunked prefill / DP 节流 / encoder |
| :968-989 | WAITING KV 分配 | allocate_slots，失败则 break |
| :1050-1096 | WAITING 登记 | append 到 running，扣减 budget |
| :1103-1114 | 断言校验 | total tokens ≤ max / running ≤ max |
| :1126-1248 | 构造输出 | NewRequestData / CachedRequestData / SchedulerOutput |

## 官方文档参考

- `docs/design/arch_overview.md` — LLM Engine 中 Scheduling 的描述
- `docs/configuration/optimization.md` — chunked prefill 相关优化配置

## 详细笔记

> 阅读会话记录：
> - 2026-08-20 session: `1c5c1b92` — 已核实"EngineCore.step() 一轮 schedule+update_from_output"主调用栈并产出三行格式

### 调用链：EngineCore.step() 一轮调度 — 2 个 RUNNING decode + 1 个 WAITING prefill

场景：引擎主循环的一步。running 队列中有 2 个正在 decode 的请求，waiting 队列中有 1 个新到的 prefill 请求。`EngineCore.step()` 调用 `scheduler.schedule()` 做两阶段调度（先 RUNNING 后 WAITING），得到 `SchedulerOutput` 交给 Executor 执行 GPU 推理，再将 `ModelRunnerOutput` 送回 `scheduler.update_from_output()` 更新请求状态、检测停止条件、构造 `EngineCoreOutputs`。这是一条同步调用栈，从 `step()` 入口一路 `→` 到底。

#### 源码调用栈（原始链路，贴着嵌套结构）

```
入口：EngineCore.step()                                        core.py:580
│
├─ scheduler.schedule()                                         core.py:591  ← 真调用点
│   └→ Scheduler.schedule()                                     scheduler.py:426（定义）
│        │
│        │  :462 kv_cache_manager.new_step_starts()
│        └→ KVCacheManager.new_step_starts                      kv_cache_manager.py:883（定义）
│        │
│        │  ═══ RUNNING 阶段 :472-675 ═══
│        │  for request in self.running:
│        │    :503-510 计算 num_new_tokens = num_tokens_with_spec - num_computed_tokens
│        │             long_prefill_token_threshold 截断、min(token_budget)
│        │
│        │    :565 kv_cache_manager.allocate_slots(request, num_new_tokens, ...)
│        │    └→ KVCacheManager.allocate_slots                  kv_cache_manager.py:345（定义）
│        │       │  检查空闲 block 是否足够，分配 new blocks
│        │       │  返回 None 则触发 preemption ↓
│        │
│        │    :577-617 preemption 循环（仅在 allocate_slots 返回 None 时）
│        │    │  PRIORITY 策略取 max(priority, arrival_time)；FCFS 取 running.pop()
│        │    │  :612 self._preempt_request(preempted_req, ...)
│        │    │  └→ _preempt_request                            scheduler.py:1269（定义）
│        │    │       :1285 _free_request_blocks(request)
│        │    │       :1288 request.status = PREEMPTED; num_computed_tokens = 0
│        │    │
│        │    :627-632 登记 scheduled_running_reqs，扣减 token_budget
│        │
│        │  ═══ WAITING 阶段 :678-1096 ═══
│        │  :679 前置门控：preempted_reqs 非空则跳过整个 WAITING 阶段
│        │  while self.waiting and token_budget > 0:
│        │    :689 _select_waiting_queue_for_scheduling()
│        │    └→ _select_waiting_queue_for_scheduling           scheduler.py:2070（定义）
│        │         FCFS: skipped_waiting 优先；PRIORITY: 比较两队列头部
│        │
│        │    :692 request = request_queue.peek_request()
│        │
│        │    :740-826 prefix cache 查询（仅 num_computed_tokens==0 时）
│        │    │  无 connector: :757 kv_cache_manager.get_computed_blocks(request)
│        │    │  └→ KVCacheManager.get_computed_blocks          kv_cache_manager.py:230（定义）
│        │    │     返回 (new_computed_blocks, num_new_local_computed_tokens, shared_prefix_boundary)
│        │
│        │    :874 num_new_tokens = request.num_tokens - num_computed_tokens
│        │    :895-896 long_prefill_token_threshold 截断（chunked prefill）
│        │    :908 num_new_tokens = min(num_new_tokens, token_budget)
│        │
│        │    :968 kv_cache_manager.allocate_slots(request, num_new_tokens, ...)
│        │    └→ KVCacheManager.allocate_slots                  kv_cache_manager.py:345
│        │       返回 None → break 停止调度新请求
│        │
│        │    :1050 self.running.append(request)
│        │    :1069 request.status = RUNNING; num_computed_tokens = num_computed_tokens
│        │    :1067-1068 扣减 token_budget
│        │
│        │  ═══ 构造输出 :1126-1248 ═══
│        │  :1131-1144 NewRequestData.from_request(req, block_ids)
│        │  └→ NewRequestData.from_request                      output.py:50（定义）
│        │
│        │  :1147 _make_cached_request_data(...)
│        │  └→ _make_cached_request_data                        scheduler.py:1405（定义）
│        │     :1454 返回 CachedRequestData
│        │
│        │  :1203-1224 构造 SchedulerOutput(...)
│        │
│        │  :1246 _update_after_schedule(scheduler_output)
│        │  └→ _update_after_schedule                           scheduler.py:1312（定义）
│        │       :1325 request.num_computed_tokens += num_scheduled_token
│        │       :1326 request.num_in_flight_tokens += num_scheduled_token
│        │       :1330 request.is_prefill_chunk = (num_computed < num_tokens)
│        │       :1359 清空 finished_req_ids / reset_preempted_req_ids
│        │
│        │  :1248 return scheduler_output
│
├─ model_executor.execute_model(scheduler_output)               core.py:592
│  （GPU 执行推理，异步 future）
│
├─ future.result()                                              core.py:598
│  （阻塞等待 ModelRunnerOutput）
│
└─ scheduler.update_from_output(scheduler_output, model_output) core.py:605  ← 真调用点
    └→ Scheduler.update_from_output                             scheduler.py:1665（定义）
         │
         │  :1728 for req_id, num_tokens_scheduled in num_scheduled_tokens.items():
         │    :1733 request.num_in_flight_tokens -= num_tokens_scheduled
         │
         │    :1804 _update_request_with_output(request, new_token_ids)
         │    └→ _update_request_with_output                    scheduler.py:2100（定义）
         │         :2109 request.append_output_token_ids(token_id)
         │         :2113 check_stop(request, max_model_len)
         │         └→ check_stop                                utils.py:94（定义）
         │              :104 EOS → FINISHED_STOPPED
         │              :113-116 max_tokens / max_model_len → FINISHED_LENGTH_CAPPED
         │
         │    stopped=True 时:
         │    :1905 finish_reason = request.get_finished_reason()
         │    :1906 _handle_stopped_request(request)
         │    └→ _handle_stopped_request                        scheduler.py:2082（定义）
         │         不可恢复 → return True（已完成）
         │    :1908 _free_request(request)
         │    └→ _free_request                                  scheduler.py:2306（定义）
         │         :2323 encoder_cache_manager.free(request)
         │         :2325 finished_req_ids.add(request_id)
         │         :2331 _free_blocks(request) → kv_cache_manager.free(request)
         │
         │    :1930-1947 构造 EngineCoreOutput(req_id, new_token_ids, finish_reason, ...)
         │    │  按 request.client_index 分组到 outputs dict
         │
         │  :1954 stopped_running_reqs → remove_all(self.running, ...)
         │  └→ remove_all                                       utils.py:62（定义）
         │
         │  :2020-2023 构造 {client_index: EngineCoreOutputs(outputs=outs)}
         │
         │  :2054 return engine_core_outputs
```

#### 三行格式（每步：做什么 / 调用链 / 补充）

```
① EngineCore.step 入口：主循环一步，串联 schedule → execute → update
   vllm/v1/engine/core.py:580 step → :591 scheduler.schedule

② schedule 初始化：创建 token_budget、清空调度列表，通知 KVCacheManager 新步开始
   scheduler.py:426 schedule → :446 token_budget=max_num_scheduled_tokens → :462 kv_cache_manager.new_step_starts

③ RUNNING 阶段 — 计算 num_new_tokens：对每个 running 请求计算本步需处理的 token 数
   scheduler.py:472 while req_index < len(running) → :503 num_new_tokens 计算 → :510 min(token_budget)
   ── decode 请求 num_new_tokens=1；长 prefill 按 long_prefill_token_threshold 截断

④ RUNNING 阶段 — KV 分配与 preemption：为 running 请求分配 KV block，不足则抢占
   scheduler.py:565 kv_cache_manager.allocate_slots → 失败进入 :577 preemption 循环 → :612 _preempt_request
   ── preemption 策略：PRIORITY 按 (priority, arrival_time) 选最低优先级；FCFS pop 队尾

⑤ WAITING 阶段 — 前置门控与队列选择：有 preemption 则跳过整个 WAITING；否则从优先队列取请求
   scheduler.py:679 前置门控 not preempted_reqs → :689 _select_waiting_queue_for_scheduling
   ── FCFS 下 skipped_waiting 优先于 waiting 队列

⑥ WAITING 阶段 — prefix cache 查询：新请求查本地 prefix cache 获取已计算 block
   scheduler.py:740 num_computed_tokens==0 分支 → :761 kv_cache_manager.get_computed_blocks(request)
   ── get_computed_blocks：拿请求的 prompt 前缀去公共缓存查最长命中，返回可复用的 block 和命中 token 数，命中部分跳过重复 prefill

⑦ WAITING 阶段 — chunked prefill 截断与 KV 分配：按 budget 截断 prefill token 数，分配 block
   scheduler.py:874 num_new_tokens = num_tokens - num_computed → :895 threshold 截断 → :908 min(token_budget) → :968 allocate_slots
   ── chunked prefill：enable_chunked_prefill=False 时超 budget 直接 break（:903）

⑧ WAITING 阶段 — 登记：请求移入 running 队列，状态置 RUNNING，扣减 budget
   scheduler.py:1050 running.append(request) → :1069 status=RUNNING → :1068 token_budget -= num_new_tokens

⑨ 构造 SchedulerOutput：将新请求打包为 NewRequestData，已调度请求打包为 CachedRequestData
   scheduler.py:1131 NewRequestData.from_request → output.py:50 → scheduler.py:1147 _make_cached_request_data → :1203 SchedulerOutput(...)

⑩ _update_after_schedule：推进每个请求的 num_computed_tokens，标记 is_prefill_chunk
   scheduler.py:1246 _update_after_schedule → :1325 num_computed_tokens += num_scheduled → :1330 is_prefill_chunk 判定

⑪ GPU 执行与等待：execute_model 提交推理任务，阻塞等 ModelRunnerOutput
   core.py:592 model_executor.execute_model(scheduler_output) → :598 future.result()
   ── 此处是同步等待，异步调度模式下使用 batch_queue 流水线化

⑫ update_from_output — 追加 token 与停止检测：遍历已调度请求，追加生成 token，检查停止条件
   core.py:605 scheduler.update_from_output → scheduler.py:1728 循环 → :1804 _update_request_with_output → :2113 check_stop
   ── check_stop 检测 EOS / stop_token / max_tokens / max_model_len / 重复模式

⑬ update_from_output — 请求完成处理：停止的请求释放 KV block，构造 EngineCoreOutput
   scheduler.py:1906 _handle_stopped_request → :1908 _free_request → :2331 _free_blocks → kv_cache_manager.free
   ── 按 client_index 分组输出到 EngineCoreOutputs

⑭ update_from_output — 组装返回值：将各 client 的输出合并为 dict[client_index, EngineCoreOutputs]
   scheduler.py:2020 {client_index: EngineCoreOutputs(outputs=outs)} → :2054 return engine_core_outputs
```

#### schedule 方法涉及长度变量

一次 schedule() 的核心就是围绕"这个请求本轮还要算多少 token"（num_new_tokens）反复计算和裁剪。按角色分三类：

请求自身进度（来自 Request，跨轮累积）
- num_prompt_tokens：prompt 的 token 数，prefill 的总量基准（request.py:141）
- num_tokens：prompt + 已生成 output 的总 token 数，"理论上要算到的位置"（request.py:275）
- num_tokens_with_spec：num_tokens 再加投机草稿 token，RUNNING 分支用它当目标（request.py:279）
- num_computed_tokens：已经算过 KV 的 token 数，"已完成进度"；== 0 表示全新请求（request.py:174）
- num_output_placeholders：异步调度中在途未回的占位 token，稳态为 0（request.py:152）

每步预算与上限（本轮共享，RUNNING 先花 WAITING 后花）
- token_budget：本步所有请求可调度的 token 总预算，初值 max_num_scheduled_tokens，每调度一个请求就扣减（:446/:632/:908）
- long_prefill_token_threshold / threshold：单个长 prefill 一步最多切多少 token，chunked prefill 的上限（:508/:894）
- max_model_len：单请求最大序列长度，防止 input position 越界（:516/:888）
- num_sampled_tokens_per_step：本步每请求采样出的 token 数（含投机），max_model_len 裁剪时要减掉它（:518）
- encoder_compute_budget：本步 encoder 输入 token 的预算，多模态请求独占的一份（:453/:524）
- num_lookahead_tokens / effective_lookahead_tokens：为投机解码预留的前瞻 slot 数，async KV load 时置 0（:568/:944）

单步计算与命中（每个请求循环内临时算出）
- num_new_tokens：本轮真正送 GPU 算的新 token 数，核心产出；decode 稳态=1，prefill 是被三层 min 裁剪后的 chunk（:503/:874）
- num_new_local_computed_tokens：本地 prefix cache 命中的 token 数，这部分跳过重复 prefill（:761/:816）
- num_external_computed_tokens：KV connector 从远程命中的 token 数（:797/:806）
- num_computed_tokens（WAITING 局部）：本地 + 远程命中之和，作为该请求这轮的起始进度（:824）
- num_spec_tokens：投机解码草稿 token 数，decode 请求 padding 到统一 batch 宽度时用（:880/:885）
- num_encoder_tokens：encoder-decoder 交叉注意力需分配的 encoder embed 数（:949/:955）

裁剪链一句话总结：`num_new_tokens` 从"目标 - 已完成"（num_tokens_with_spec/num_tokens − num_computed_tokens）算出理想值，再依次被 long_prefill_threshold（切 chunk）→ token_budget（抢预算）→ max_model_len（防越界）三层 min 压到本轮实际可算的量。

#### 抢占判断
schedule 调用 kv_cache_manager.available_blocks 获取可用block
kv_cache_manager 不直接操作显存，通过进行通信 ModelRunner 操作
 EngineCore 进程（调度侧）
    KVCacheManager.allocate_slots 返回 block_id 列表
      ↓ 存入 scheduler 的 req_to_new_blocks，打包进 SchedulerOutput
      ↓ execute_model 通过 collective_rpc → ZMQ 发到 Worker（abstract.py:224）
  ── 跨进程边界：block_id 只是整数，随消息传过去 ──
  Worker 进程（GPU 侧）
    ModelRunner 收到 SchedulerOutput，读出 block_id
      ↓ 构造 attention metadata（block table）
    attention kernel (PagedAttention) 拿 block_id 当页索引，去 GPU 上的 KV tensor 读写


## 反馈给规划Agent

- [ ] 骨架中"行范围"速查表的行号与当前代码有偏差（如 WAITING num_new_tokens 表中写 :861-938，实际 long_prefill 截断在 :894-896，chunked prefill budget 截断在 :901-908），建议注明"行号仅供定位，以函数名为准"
- [ ] Scheduler 文件已达 ~2900 行，`update_from_output` 的复杂度（spec decode 回退、grammar advance、routed experts 回读）足以独立成一节或子章节，当前骨架未充分覆盖
