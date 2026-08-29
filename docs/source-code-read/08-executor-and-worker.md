# 第8章：Executor 与 Worker

> 一句话：Executor 负责管理 GPU Worker 进程的生命周期和通信，Worker 负责在单个 GPU 上加载模型和执行推理，两者构成 V1 的执行层。

## 涉及文件

| 文件 | 行数 | 职责 |
|------|------|------|
| `vllm/v1/executor/abstract.py` | ~380 | Executor 抽象基类：定义 execute_model / initialize 等接口 |
| `vllm/v1/executor/multiproc_executor.py` | ~1101 | MultiprocExecutor：多进程执行器，spawn Worker 子进程 |
| `vllm/v1/executor/uniproc_executor.py` | ~196 | UniprocExecutor：单进程执行器，Worker 在主进程内 |
| `vllm/v1/worker/gpu_worker.py` | ~1399 | GPUWorker：单 GPU 工作者，模型加载、内存分析、KV Cache 初始化 |
| `vllm/v1/worker/worker_base.py` | ~358 | WorkerBase：Worker 抽象接口定义 |

## 关键问题（带着这些问题读）

1. Engine Core 如何选择使用 MultiprocExecutor 还是 UniprocExecutor？选择依据是什么？
2. MultiprocExecutor 如何启动 Worker 子进程？数据（权重、KV Cache）是如何在进程间共享的？
3. GPUWorker 的初始化顺序是什么？`init_device` → `load_model` → `determine_available_memory` → `initialize_cache` 的流程？
4. Worker 的 `execute_model()` 接收什么输入、返回什么输出？输入输出是如何跨进程传递的？
5. Ray Executor 与 MultiprocExecutor 的区别在哪？什么场景必须用 Ray？

## 调用链概览

```
EngineCore 初始化:
  → Executor.create(vllm_config)
    → MultiprocExecutor.__init__()
      → spawn N 个 Worker 子进程
      → Worker.init_device() → 绑定 GPU
      → Worker.load_model() → 加载权重
      → Worker.determine_available_memory() → 探测可用显存
      → Worker.initialize_cache() → 分配 KV Cache

每步推理:
  EngineCore → Executor.execute_model(scheduler_output)
    → 广播输入给所有 Worker
    → Worker.execute_model() → ModelRunner.execute_model()
    → 收集输出 → 返回给 EngineCore
```

## 官方文档参考

- `docs/design/arch_overview.md` — Worker、GPU Worker Processes 一节
- `docs/design/multiprocessing.md` — Python 多进程方法选择的权衡

## 本次阅读校准

> source-profiler 于 2026-08-27 访谈生成，供 source-reader 定制文档

- Q 主力语言/对 Python 多进程熟悉度？ → A Python 为主，multiprocessing 基本用法了解但没深入写过复杂 IPC
- Q 学本章的重心？（设计思想 / 底层细节 / 兼顾） → A 两者兼顾，既想懂设计决策也想了解关键路径的实现细节
- Q 本章涉及 [Python multiprocessing spawn+Pipe, 共享内存 IPC (shm_broadcast/MessageQueue), GPU 显存探测与 memory profiling, PP 异步通信]，哪些不熟？ → A multiprocessing spawn+Pipe 已熟悉；共享内存 IPC、GPU 显存探测、PP 异步通信三个不熟
- Q 本章最想搞清的场景？（候选：①MultiprocExecutor 启动全流程 ②每步推理 execute_model 全路径 ③Worker 显存探测与 KV Cache 分配 ④Sleep/Wake 显存释放与恢复） → A 选①MultiprocExecutor 启动全流程：EngineCore 初始化时如何 spawn Worker、建立 MessageQueue IPC 通道、完成 init_device/load_model/显存探测
- Q [MessageQueue/shm_broadcast] 更能接受哪种解释切入？（环形缓冲区类比 / 数据流图 / 直接讲源码对象） → A 直接讲源码对象：从 MessageQueue 的字段和方法入手，看它怎么分配 shm、怎么序列化、怎么同步
- Q [GPU 显存探测] 更能接受哪种解释切入？（先讲策略再看代码 / 直接讲源码流程） → A 先讲策略再看代码：先用一两句讲清楚为什么要探测、探测思路是什么，然后再走代码
- Q [PP 异步通信] 更能接受哪种解释切入？（流水线类比 / 直接看 execute_model 中的 PP 代码） → A 用流水线类比：先把 PP 多阶段类比成工厂流水线，再看 isend/irecv 如何实现
- Q 项目内部晦涩标识符是否需要额外解释？ → A 需要，首次出现时加一句「讲人话」的解释

→ 给 reader 的落地建议：以「MultiprocExecutor 启动全流程」为真实调用案例主线（EngineCore.__init__ → Executor.create → MultiprocExecutor._init_executor → WorkerProc.make_worker_process → WorkerProc.__init__ → init_device/load_model → _init_message_queues → wait_for_ready）；multiprocessing spawn/Pipe 部分可略讲（读者已熟悉）；MessageQueue/shm_broadcast 直接从源码对象的字段和方法入手讲；GPU 显存探测先讲策略（总显存 - 权重 - 激活 - CUDA graph = 可用 KV Cache）再走代码；PP 异步通信用流水线类比引入再看 isend/irecv；项目内部晦涩标识符（WorkerWrapperBase、rpc_broadcast_mq、collective_rpc、output_rank、death_pipe 等）首次出现时加一句通俗解释；深度兼顾设计思想和关键路径实现细节。

## 详细笔记

> 阅读会话记录：
> - 2026-08-27 session: `3eb61158` — 已核实"MultiprocExecutor 启动全流程"主调用栈并产出三行格式；覆盖从 EngineCore 创建 Executor 到子进程完成 init_device/load_model/建立 MessageQueue IPC、再经 collective_rpc 完成显存探测与 KV Cache 分配的完整链路

### 调用链：MultiprocExecutor 启动全流程 — EngineCore 创建 Executor → 子进程 init_device/load_model → MessageQueue IPC 就绪 → collective_rpc 完成显存探测与 KV Cache 分配

从 `EngineCore.__init__` 的 `executor_class(vllm_config)` 进入，一路走到子进程里 Worker 完成设备初始化、模型加载、消息队列建立，再回到父进程经 collective_rpc 完成显存探测与 KV Cache 分配。链路在"父进程 spawn 子进程"处断开为两段：第一段是父进程侧的 Executor 初始化与 spawn 逻辑，第二段是子进程侧的 Worker 初始化。两段通过 `Pipe` 传递 READY 信号汇合，之后经 `MessageQueue` IPC 通道执行 collective_rpc 完成剩余初始化。

#### 源码调用栈（原始链路，贴着嵌套结构）

```
═══ 第一段：父进程 — Executor 创建与 Worker 进程 spawn ═══

入口：EngineCore.__init__                                core.py:106
│
executor_class(vllm_config)                              core.py:132  ← 真调用点
 └→ MultiprocExecutor.__init__                           multiproc_executor.py:111（定义）
      │  :113 调用 super().__init__ ↓
      └→ Executor.__init__                               abstract.py:95（定义）
           │  :109 调用 self._init_executor() ↓
           └⇒ MultiprocExecutor._init_executor           multiproc_executor.py:115（定义）
                │  ⇒ 虚派发三要素：
                │    ① 运行时实例是 MultiprocExecutor（core.py:132 传入的 executor_class）
                │    ② executor_class 由 Executor.get_class() (abstract.py:48) 根据
                │       parallel_config.distributed_executor_backend == "mp" 在 :69 返回
                │    ③ _init_executor 是 Executor 的 @abstractmethod (abstract.py:114)，
                │       MultiprocExecutor 在 :115 覆写
                │
                │  :122 _get_parallel_sizes() 取 tp/pp/pcp 大小
                │  :130 set_multiprocessing_worker_envs() 设置 OMP_NUM_THREADS 等环境变量
                │
                │  :156 创建 rpc_broadcast_mq ↓
                ├→ MessageQueue(world_size, local_world_size, ...)
                │    shm_broadcast.py:464（定义）
                │    MessageQueue 是基于共享内存的广播队列。内部核心：
                │    - ShmRingBuffer（:490）：一块 mmap 共享内存，按 max_chunks × max_chunk_bytes
                │      布局环形缓冲区，元数据字节标记每个 chunk 的写入/已读状态
                │    - ZMQ XPUB/SUB socket（:495/:525）：本地用 IPC 传大数据，远程用 TCP
                │    - Handle（:545）：@dataclass，持有 buffer_handle/subscribe_addr 等连接信息，
                │      可序列化后传给子进程用于 create_from_handle 重建读端
                │
                │  :162 export_handle() 导出 Handle 供子进程重建读端
                │
                │  :164 context = get_mp_context() 获取 multiprocessing 上下文（spawn/fork）
                │  :165 shared_worker_lock = context.Lock() 创建跨进程共享锁
                │
                │  :181 for local_rank in range(local_world_size): 逐 rank 创建 Worker 子进程 ↓
                ├→ WorkerProc.make_worker_process(...)     multiproc_executor.py:684（定义）
                │    │  :696 context.Pipe(duplex=False) 创建 ready_pipe（子→父发 READY 信号）
                │    │  :698 context.Pipe(duplex=False) 创建 death_pipe（父退出时子检测到 EOF）
                │    │       death_pipe 是一条"生死管道"：父进程持有写端 death_writer，
                │    │       子进程持有读端 death_reader；父进程退出/崩溃时写端关闭，
                │    │       子进程 recv() 抛 EOFError，触发自行退出
                │    │
                │    │  :716 context.Process(target=WorkerProc.worker_main, ...)
                │    │       spawn 子进程，入口是 worker_main 静态方法
                │    │  :727 proc.start() 启动子进程
                │    │
                │    └→ 返回 UnreadyWorkerProcHandle(proc, rank, ready_reader, death_writer)
                │         UnreadyWorkerProcHandle 是一个 @dataclass（:541），
                │         持有子进程句柄 proc、就绪管道读端 ready_pipe、生死管道写端 death_writer
                │
                │  :206 等待所有子进程就绪 ↓
                └→ WorkerProc.wait_for_ready(unready_workers)   multiproc_executor.py:758（定义）
                     │  :771 multiprocessing.connection.wait(pipes.keys()) 阻塞等管道可读
                     │  :777 pipe.recv() 接收子进程发来的 READY 消息（含 response_mq Handle）
                     │  :782 wait_for_response_handle_ready() 用 Handle 在父进程重建 response_mq 读端
                     └→ 返回 list[WorkerProcHandle]
                          WorkerProcHandle（:551）持有 proc、worker_response_mq、death_writer

    ─── 父进程 _init_executor 后续（:206 之后）───
    :237 rpc_broadcast_mq.wait_until_ready() 等所有 Worker 的 rpc_broadcast_mq 读端就绪
    :240 对每个 response_mq 调 wait_until_ready() 等响应队列就绪
    :258 self.output_rank = self._get_output_rank() 确定哪个 rank 返回推理结果
         output_rank（:520）= 最后一个 PP stage 的第一个 TP rank
         （即 world_size - tp_size * pcp_size）

═══ 第二段：子进程 — Worker 初始化（WorkerProc.worker_main → WorkerProc.__init__）═══
    注：此段运行在 spawn 出的子进程中，与第一段不在同一进程

WorkerProc.worker_main(...)                              multiproc_executor.py:832（定义）
│  :890 创建 WorkerProc 实例 ↓
│
WorkerProc.__init__(vllm_config, local_rank, rank, ...)  multiproc_executor.py:619（定义）
│
│  :630 创建 WorkerWrapperBase ↓
├→ WorkerWrapperBase(rpc_rank=local_rank, global_rank=rank)
│    worker_base.py:196（定义）
│    WorkerWrapperBase 是 Worker 的"外壳"，负责延迟初始化真正的 Worker 实例。
│    持有 rpc_rank（executor 内排名）和 global_rank（全局排名）
│
│  :643 调用 wrapper.init_worker(all_kwargs) ↓
├→ WorkerWrapperBase.init_worker                         worker_base.py:230（定义）
│    │  :251 resolve_obj_by_qualname(parallel_config.worker_cls) 解析 worker 类名字符串
│    │       worker_cls 在 CUDA 平台由 cuda.py:313 设为 "vllm.v1.worker.gpu_worker.Worker"
│    │  :319 self.worker = worker_class(**kwargs) 实例化真正的 Worker ↓
│    └⇒ Worker.__init__                                  gpu_worker.py:128（定义）
│         ⇒ 虚派发三要素：
│           ① 运行时是 gpu_worker.Worker
│           ② worker_cls 字符串在 cuda.py:313 设定，init_worker :250 用 resolve_obj_by_qualname 解析
│           ③ 由 parallel_config.worker_cls 字符串动态解析得到具体类
│         │  :137 super().__init__(...) 调 WorkerBase.__init__（worker_base.py:45）
│         │       设置 vllm_config、device_config、rank 等基础属性
│         └→ 返回 Worker 实例
│
│  :651 self.worker.init_device() ↓
├→ WorkerWrapperBase.init_device                         worker_base.py:327（定义）
│    │  :331 self.worker.init_device() ↓（self.worker 是 Worker 实例）
│    └→ Worker.init_device                               gpu_worker.py:305（定义）
│         │  :368 self.device = torch.device(f"cuda:{visible_device_index}")
│         │       绑定 GPU 设备
│         │  :369 torch.accelerator.set_device_index(self.device) 设为当前设备
│         │
│         │  :377 init_worker_distributed_environment(...) ↓
│         ├→ init_worker_distributed_environment          gpu_worker.py:1357（定义）
│         │    │  :1381 init_distributed_environment(...) 初始化 torch.distributed 进程组
│         │    │  :1390 ensure_model_parallel_initialized(...) 建立 TP/PP/PCP 并行组
│         │    └→ 返回
│         │
│         │  :396 self.init_snapshot = MemorySnapshot(device=self.device)
│         │       记录当前显存快照（初始可用显存）
│         │  :397 self.requested_memory = request_memory(init_snapshot, cache_config)
│         │       计算本次可申请的显存上限 = 总显存 × gpu_memory_utilization
│         │
│         │  :420-424 构造 GPUModelRunner ↓
│         └→ GPUModelRunner(vllm_config, device)
│              GPUModelRunner 是模型执行器，负责 forward pass、CUDA graph 捕获等
│
│  :659 self.worker.load_model() ↓
│       （WorkerWrapperBase 无 load_model 方法，:333 __getattr__ 委托给 self.worker）
├⇒ Worker.load_model                                    gpu_worker.py:436（定义）
│    ⇒ 虚派发三要素：
│      ① 运行时是 gpu_worker.Worker（上文 init_worker :319 创建）
│      ② self.worker 在 WorkerWrapperBase.init_worker :319 赋值
│      ③ __getattr__(:333) 将未定义属性转发给 self.worker
│    │  :438 进入 _maybe_get_memory_pool_context(tag="weights")
│    │       若启用 CuMem allocator，将权重分配标记为 "weights" 以支持 sleep/wake
│    │  :443 self.model_runner.load_model(...) 真正加载模型权重到 GPU
│    └→ 返回
│
│  :677 self._init_message_queues(input_shm_handle, vllm_config) ↓
└→ WorkerProc._init_message_queues                       multiproc_executor.py:586（定义）
     │  单节点路径（nnodes_within_dp == 1）：
     │  :591 MessageQueue.create_from_handle(input_shm_handle, rank)
     │       用父进程传来的 Handle 重建 rpc_broadcast_mq 的读端
     │       在共享内存上建立读者视角的 ShmRingBuffer，连接 ZMQ SUB socket
     │  :596 MessageQueue(1, 1) 创建 worker_response_mq（1 个写者 1 个本地读者）
     │       Worker 将推理结果写入此队列，父进程从中读取
     └→ 返回

    ─── 子进程 worker_main 后续（WorkerProc.__init__ 返回后）───
    :898 ready_writer.send({"status": "READY", "handle": ..., "peer_response_handles": ...})
         通过 Pipe 发 READY 信号给父进程，附带 response_mq 的 Handle
    :909 rpc_broadcast_mq.wait_until_ready() 等 rpc 广播队列读端就绪
    :910 worker_response_mq.wait_until_ready() 等响应队列就绪
    :914 worker.worker_busy_loop() 进入工作循环，等待 collective_rpc 指令

═══ 第三段：父进程经 collective_rpc 完成显存探测与 KV Cache 分配 ═══
    注：Worker 已进入 busy_loop，父进程通过 MessageQueue 发指令、收结果
    collective_rpc（:365）将 (method, args, kwargs, output_rank) 序列化后
    enqueue 到 rpc_broadcast_mq，所有 Worker 的 busy_loop（:1012）同时 dequeue，
    调用对应方法，结果 enqueue 到各自的 worker_response_mq，父进程从 response_mqs dequeue

EngineCore._initialize_kv_caches(vllm_config)            core.py:250（定义），:143 调用
│
│  :257 self.model_executor.get_kv_cache_specs() ↓
│       ──╌╌ collective_rpc("get_kv_cache_spec") 跨进程 ╌╌──
│       Worker 侧：Worker.get_kv_cache_spec (gpu_worker.py:635)
│       → self.model_runner.get_kv_cache_spec()
│       返回各注意力层需要的 KVCacheSpec（block_size、head 数、dtype 等）
│
│  :293 self.model_executor.determine_available_memory() ↓
│       ──╌╌ collective_rpc("determine_available_memory") 跨进程 ╌╌──
│       Worker 侧：Worker.determine_available_memory (gpu_worker.py:461)
│       显存探测策略：用 memory_profiling 上下文管理器包裹一次 profile_run()
│       （即用 max_num_batched_tokens 大小的 dummy batch 执行一次前向传播），
│       测量峰值激活显存；然后用公式：
│         available_kv_cache = requested_memory - non_kv_cache_memory - cudagraph_estimate
│       其中 requested_memory = 总显存 × gpu_memory_utilization，
│       non_kv_cache_memory = 权重 + 峰值激活
│       返回可用于 KV Cache 的字节数
│
│  :304 get_kv_cache_configs(vllm_config, kv_cache_specs, available_gpu_memory)
│       根据 KVCacheSpec 和可用显存，计算每层的 block 数量，生成 KVCacheConfig
│
│  :326 self.model_executor.initialize_from_config(kv_cache_configs) ↓
│       ──╌╌ collective_rpc("initialize_from_config") 跨进程 ╌╌──
│       Worker 侧：Worker.initialize_from_config (gpu_worker.py:651)
│       :666 self.model_runner.initialize_kv_cache(kv_cache_config)
│       在 GPU 上分配 KV Cache 张量
│
│  :328 self.model_executor.compile_or_warm_up_model() ↓
│       ──╌╌ collective_rpc("compile_or_warm_up_model") 跨进程 ╌╌──
│       Worker 侧：Worker.compile_or_warm_up_model (gpu_worker.py:680)
│       执行模型编译/预热、CUDA graph 捕获
│
└→ 返回 kv_cache_config
```

#### 三行格式（每步：做什么 / 调用链 / 补充）

```
═══ 第一段：父进程 — Executor 创建与 Worker 进程 spawn ═══

① EngineCore 创建 Executor：实例化 MultiprocExecutor，触发 _init_executor
   vllm/v1/engine/core.py:132 executor_class(vllm_config)
     → multiproc_executor.py:113 super().__init__
     → abstract.py:109 self._init_executor()
     ⇒ multiproc_executor.py:115 MultiprocExecutor._init_executor
   ── ⇒ 虚派发：executor_class 由 Executor.get_class (abstract.py:48) 根据 distributed_executor_backend=="mp" 在 :69 匹配、:72 赋值 MultiprocExecutor；_init_executor 是 Executor 的 @abstractmethod(:114)，MultiprocExecutor 在 :115 覆写

② 创建 rpc_broadcast_mq：父进程侧建立广播消息队列，用于向所有 Worker 发送 collective_rpc 指令
   multiproc_executor.py:156 MessageQueue(world_size, local_world_size, ...)
     → shm_broadcast.py:490 ShmRingBuffer(n_local_reader, max_chunk_bytes, max_chunks)
   ── MessageQueue 是基于共享内存的广播队列：ShmRingBuffer 在 mmap 共享内存上布局环形缓冲区（max_chunks 个 chunk，每个 max_chunk_bytes），元数据字节标记写入/已读状态；ZMQ XPUB socket 传大数据；Handle(@dataclass, :453) 持有连接信息，可序列化传给子进程用 create_from_handle 重建读端

③ 逐 rank spawn Worker 子进程：创建 ready_pipe / death_pipe，启动子进程
   multiproc_executor.py:187 WorkerProc.make_worker_process(...)
     → :696 context.Pipe() 创建 ready_pipe
     → :698 context.Pipe() 创建 death_pipe
     → :716 context.Process(target=WorkerProc.worker_main, ...)
     → :727 proc.start()
   ── death_pipe 是"生死管道"：父进程持 death_writer，子进程持 death_reader；父崩溃时写端关闭，子进程 recv() 抛 EOFError 触发退出。返回 UnreadyWorkerProcHandle(@dataclass, :541)

④ 等待子进程就绪：阻塞直到所有 Worker 通过 ready_pipe 发送 READY
   multiproc_executor.py:206 WorkerProc.wait_for_ready(unready_workers)
     → :771 multiprocessing.connection.wait(pipes)
     → :777 pipe.recv() 接收 READY + response_mq Handle
     → :782 wait_for_response_handle_ready() 重建 response_mq 读端

⑤ IPC 通道握手：等待所有 MessageQueue 读写端就绪
   multiproc_executor.py:238 rpc_broadcast_mq.wait_until_ready()
   multiproc_executor.py:240-241 对每个 response_mq 调 wait_until_ready()
   ── output_rank(:258) = world_size - tp_size * pcp_size，即最后一个 PP stage 的首个 TP rank，推理结果只由该 rank 返回

═══ 第二段：子进程 — Worker 初始化 ═══
    注：以下运行在 make_worker_process spawn 出的子进程中

⑥ 子进程入口 worker_main：设置信号处理、创建 WorkerProc 实例
   multiproc_executor.py:832 WorkerProc.worker_main(...)
     → :890 WorkerProc(...)

⑦ 创建 WorkerWrapperBase 并初始化真正的 Worker：解析 worker_cls 字符串，实例化 GPU Worker
   multiproc_executor.py:630 WorkerWrapperBase(rpc_rank, global_rank)
   multiproc_executor.py:643 wrapper.init_worker(all_kwargs)
     → worker_base.py:251 resolve_obj_by_qualname(worker_cls)
     → worker_base.py:319 self.worker = worker_class(**kwargs)
     ⇒ gpu_worker.py:128 Worker.__init__
   ── ⇒ 虚派发：worker_cls 由 cuda.py:313 设为 "vllm.v1.worker.gpu_worker.Worker"，init_worker :250 用 resolve_obj_by_qualname 解析字符串得到具体类。WorkerWrapperBase 是 Worker 的"外壳"，负责延迟初始化和属性委托（__getattr__ :333）

⑧ init_device：绑定 GPU、初始化分布式通信、记录显存快照、构造 ModelRunner
   multiproc_executor.py:651 self.worker.init_device()
     → worker_base.py:331 self.worker.init_device()
     → gpu_worker.py:368 self.device = torch.device("cuda:...")
     → gpu_worker.py:377 init_worker_distributed_environment(...)
       → gpu_worker.py:1381 init_distributed_environment(...) 初始化 torch.distributed
       → gpu_worker.py:1390 ensure_model_parallel_initialized(...) 建立 TP/PP 并行组
     → gpu_worker.py:396 MemorySnapshot(device) 记录初始显存
     → gpu_worker.py:420-424 GPUModelRunner(vllm_config, device)

⑨ load_model：在 CuMem pool 保护下加载模型权重到 GPU
   multiproc_executor.py:659 self.worker.load_model()
     ⇒ gpu_worker.py:436 Worker.load_model
     → gpu_worker.py:443 self.model_runner.load_model(...)
   ── ⇒ 虚派发：WorkerWrapperBase 无 load_model，__getattr__(:333) 将调用转发给 self.worker（gpu_worker.Worker 实例）。_maybe_get_memory_pool_context(tag="weights") 将权重分配标记为 "weights" 以支持 sleep/wake 显存释放与恢复

⑩ 建立子进程侧 MessageQueue：用父进程传来的 Handle 重建 rpc_broadcast_mq 读端，创建 worker_response_mq
   multiproc_executor.py:677 self._init_message_queues(input_shm_handle, vllm_config)
     → :591 MessageQueue.create_from_handle(input_shm_handle, rank) 重建 rpc 广播队列读端
     → :596 MessageQueue(1, 1) 创建 worker_response_mq
   ── create_from_handle (shm_broadcast.py:560) 用 Handle 中的 buffer_handle 在共享内存上建立读者视角的 ShmRingBuffer，连接 ZMQ SUB socket；worker_response_mq 是 Worker→Executor 方向的结果回传队列

⑪ 发送 READY 并进入工作循环：通知父进程就绪，等待 IPC 握手后进入 busy_loop
   multiproc_executor.py:898 ready_writer.send({"status":"READY", "handle":..., ...})
   multiproc_executor.py:914 worker.worker_busy_loop()
     → :1012 rpc_broadcast_mq.dequeue(indefinite=True)
     → :1017-1021 getattr(self.worker, method)(*args, **kwargs)
   ── busy_loop 是 Worker 子进程的主循环：不断从 rpc_broadcast_mq dequeue 指令，反射调用 Worker 方法，结果 enqueue 到 worker_response_mq

═══ 第三段：父进程经 collective_rpc 完成显存探测与 KV Cache 分配 ═══

⑫ 显存探测：profile_run 执行 dummy forward，测峰值激活，计算可用 KV Cache 显存
   core.py:293 self.model_executor.determine_available_memory()
     → abstract.py:147 collective_rpc("determine_available_memory")
     ──╌╌ MessageQueue IPC 跨进程 ╌╌──
     Worker 侧：gpu_worker.py:461 Worker.determine_available_memory
     → :501-505 memory_profiling(...) 上下文中 model_runner.profile_run()
     → :545-548 available = requested_memory - non_kv_cache_memory - cudagraph_estimate
   ── 显存探测策略：总显存 × gpu_memory_utilization = requested_memory（可申请上限）；profile_run 用 max_num_batched_tokens 大小的 dummy batch 执行一次前向传播测峰值激活；最终 available_kv_cache = requested - 权重 - 激活 - CUDA graph 估算

⑬ 分配 KV Cache：根据探测结果计算 block 数量，在 GPU 上分配 KV Cache 张量
   core.py:326 self.model_executor.initialize_from_config(kv_cache_configs)
     → abstract.py:120 collective_rpc("initialize_from_config")
     ──╌╌ MessageQueue IPC 跨进程 ╌╌──
     Worker 侧：gpu_worker.py:651 Worker.initialize_from_config
     → :666 self.model_runner.initialize_kv_cache(kv_cache_config)

⑭ 编译预热：模型编译/预热、CUDA graph 捕获
   core.py:328 self.model_executor.compile_or_warm_up_model()
     → abstract.py:124 collective_rpc("compile_or_warm_up_model")
     ──╌╌ MessageQueue IPC 跨进程 ╌╌──
     Worker 侧：gpu_worker.py:680 Worker.compile_or_warm_up_model
     → :709 model_runner._dummy_run(...) 预热
     → :718 model_runner.capture_model() 捕获 CUDA graph
```

## 反馈给规划Agent

- [ ] 骨架涉及文件列表建议补充 `vllm/distributed/device_communicators/shm_broadcast.py`（~900 行），MessageQueue 和 ShmRingBuffer 是 MultiprocExecutor IPC 的核心实现，在本章链路中占据关键位置
- [ ] 骨架涉及文件列表建议补充 `vllm/v1/engine/core.py` 中 `_initialize_kv_caches` 方法（:250-349），该方法是 Executor 初始化后半段的驱动入口，串联了 get_kv_cache_specs / determine_available_memory / initialize_from_config / compile_or_warm_up_model 四步 collective_rpc，逻辑上属于 Executor-Worker 交互
- [ ] Ray Executor 相关问题（关键问题 5）在本章涉及文件中无法充分回答，`ray_executor.py` 未列入涉及文件，建议要么加入要么将该问题移至单独章节
