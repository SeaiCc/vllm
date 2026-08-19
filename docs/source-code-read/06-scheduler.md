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

> （实际阅读后填充）
