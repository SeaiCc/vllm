# source-checker 检查日志：第8章 Executor 与 Worker

> 检查时间：2026-08-27
> 骨架文件：docs/source-code-read/08-executor-and-worker.md

## 调用链：MultiprocExecutor 启动全流程

### 第一段：父进程

- ①-1 PASS: `core.py:132 executor_class(vllm_config) → multiproc_executor.py:113 super().__init__`
  - 源码：line 113 `super().__init__(vllm_config)` 确认
- ①-2 PASS: `→ abstract.py:109 self._init_executor()`
  - 源码：line 109 `self._init_executor()` 确认
- ①-3 PASS (⇒): `⇒ multiproc_executor.py:115 MultiprocExecutor._init_executor`
  - 三要素：executor_class 路径（abstract.py:48→:72）、@abstractmethod 在 :114、覆写在 :115 均确认
- ①-3 FIXED: `abstract.py:69` 说明文字
  - 修复前：`在 :69 返回 MultiprocExecutor`（:69 是 elif 条件行，赋值在 :72）
  - 修复后：`在 :69 匹配、:72 赋值 MultiprocExecutor`
  - 修复依据：源码 abstract.py:69 `elif distributed_executor_backend == "mp":` 是条件行；`:72 executor_class = MultiprocExecutor` 才是赋值行

- ②-1 PASS: `multiproc_executor.py:156 MessageQueue(...) → shm_broadcast.py:490 ShmRingBuffer(...)`
  - 源码：line 490 `self.buffer = ShmRingBuffer(n_local_reader, max_chunk_bytes, max_chunks)` 确认
- ②-2 PASS: `Handle(@dataclass, :453)` 说明
  - 源码：shm_broadcast.py:453 `@dataclass` + line 454 `class Handle:` 确认

- ③-1 PASS: `multiproc_executor.py:187 WorkerProc.make_worker_process(...)`
  - 源码：line 187 `unready_worker_handle = WorkerProc.make_worker_process(...)` 确认（在 for 循环体内）
- ③-2 PASS: `→ :696 context.Pipe()` / `→ :698 context.Pipe()`
  - 源码：696 ready_pipe, 698 death_pipe 均确认
- ③-3 PASS: `→ :716 context.Process(target=WorkerProc.worker_main, ...)`
  - 源码：line 716 `proc = context.Process(target=WorkerProc.worker_main, ...)` 确认
- ③-4 PASS: `→ :727 proc.start()`
  - 源码：line 727 `proc.start()` 确认

- ④-1 PASS: `multiproc_executor.py:206 WorkerProc.wait_for_ready(unready_workers)`
  - 源码：line 206 `self.workers = WorkerProc.wait_for_ready(unready_workers)` 确认
- ④-2 PASS: `→ :771 multiprocessing.connection.wait(pipes)`
  - 源码：line 771 `ready = multiprocessing.connection.wait(pipes.keys())` 确认
- ④-3 PASS: `→ :777 pipe.recv()`
  - 源码：line 777 `response: dict[str, Any] = pipe.recv()` 确认
- ④-4 PASS: `→ :782 wait_for_response_handle_ready()`
  - 源码：line 782 `ready_proc_handles[idx] = WorkerProc.wait_for_response_handle_ready(response, unready_proc_handle)` 确认

- ⑤-1 PASS: `multiproc_executor.py:238 rpc_broadcast_mq.wait_until_ready()`
  - 源码：line 238 `self.rpc_broadcast_mq.wait_until_ready()` 确认
- ⑤-2 PASS: `multiproc_executor.py:240-241 对每个 response_mq 调 wait_until_ready()`
  - 源码：line 240 `for response_mq in self.response_mqs:` + line 241 `response_mq.wait_until_ready()` 确认

### 第二段：子进程

- ⑥-1 PASS: `multiproc_executor.py:832 WorkerProc.worker_main(...) → :890 WorkerProc(...)`
  - 源码：line 832 `def worker_main(*args, **kwargs):`；line 890 `worker = WorkerProc(*args, **kwargs)` 确认

- ⑦-1 PASS: `multiproc_executor.py:630 WorkerWrapperBase(rpc_rank, global_rank)`
  - 源码：line 630 `wrapper = WorkerWrapperBase(rpc_rank=local_rank, global_rank=rank)` 确认
- ⑦-2 PASS: `multiproc_executor.py:643 wrapper.init_worker(all_kwargs)`
  - 源码：line 643 `wrapper.init_worker(all_kwargs)` 确认
- ⑦-3 PASS: `→ worker_base.py:251 resolve_obj_by_qualname(worker_cls)`
  - 源码：line 251 `worker_class: type[WorkerBase] = resolve_obj_by_qualname(parallel_config.worker_cls)` 确认
- ⑦-4 PASS: `→ worker_base.py:319 self.worker = worker_class(**kwargs)`
  - 源码：line 319 `self.worker = worker_class(**kwargs)` 确认（实际在 `with set_current_vllm_config` 块内）
- ⑦-5 PASS (⇒): `⇒ gpu_worker.py:128 Worker.__init__`
  - 三要素：worker_cls 字符串路径 + resolve_obj_by_qualname + :319 赋值均有说明

- ⑧-1 PASS: `multiproc_executor.py:651 self.worker.init_device() → worker_base.py:331 self.worker.init_device()`
  - 源码：multiproc_executor.py:651 + worker_base.py:331 均确认
- ⑧-2 PASS: `→ gpu_worker.py:368 self.device = torch.device("cuda:...")`
  - 源码：line 368 `self.device = torch.device(f"cuda:{visible_device_index}")` 确认
- ⑧-3 PASS: `→ gpu_worker.py:377 init_worker_distributed_environment(...)`
  - 源码：line 377 `init_worker_distributed_environment(...)` 确认
- ⑧-4 PASS: `→ gpu_worker.py:1381 init_distributed_environment(...)` + `→ gpu_worker.py:1390 ensure_model_parallel_initialized(...)`
  - 源码：line 1381 + 1390 均确认
- ⑧-5 PASS: `→ gpu_worker.py:396 MemorySnapshot(device)`
  - 源码：line 396 `self.init_snapshot = init_snapshot = MemorySnapshot(device=self.device)` 确认
- ⑧-6 PASS: `→ gpu_worker.py:420-424 GPUModelRunner(vllm_config, device)`
  - 源码：420-424 构造 GPUModelRunner（含条件分支）确认

- ⑨-1 PASS: `multiproc_executor.py:659 self.worker.load_model()`
  - 源码：line 659 `self.worker.load_model()` 确认
- ⑨-2 PASS (⇒): `⇒ gpu_worker.py:436 Worker.load_model`
  - 三要素：WorkerWrapperBase.__getattr__(:333) 转发给 self.worker 说明完整
  - 源码：worker_base.py:333 `def __getattr__(self, attr: str): return getattr(self.worker, attr)` 确认
- ⑨-3 PASS: `→ gpu_worker.py:443 self.model_runner.load_model(...)`
  - 源码：line 443 `self.model_runner.load_model(load_dummy_weights=load_dummy_weights)` 确认

- ⑩-1 PASS: `multiproc_executor.py:677 self._init_message_queues(input_shm_handle, vllm_config)`
  - 源码：line 677 `self._init_message_queues(input_shm_handle, vllm_config)` 确认
- ⑩-2 PASS: `→ :591 MessageQueue.create_from_handle(input_shm_handle, rank)`
  - 源码：line 591 `self.rpc_broadcast_mq = MessageQueue.create_from_handle(input_shm_handle, self.worker.rank)` 确认
- ⑩-3 PASS: `→ :596 MessageQueue(1, 1)`
  - 源码：line 596 `self.worker_response_mq = MessageQueue(1, 1)` 确认
- ⑩-4 PASS: `create_from_handle (shm_broadcast.py:560)`
  - 源码：line 560 `def create_from_handle(handle: Handle, rank) -> "MessageQueue":` 确认

- ⑪-1 PASS: `multiproc_executor.py:898 ready_writer.send(...)`
  - 源码：line 898 `ready_writer.send({"status": WorkerProc.READY_STR, "handle": ..., ...})` 确认
- ⑪-2 PASS: `multiproc_executor.py:914 worker.worker_busy_loop()`
  - 源码：line 914 `worker.worker_busy_loop()` 确认
- ⑪-3 PASS: `→ :1012 rpc_broadcast_mq.dequeue(indefinite=True)`
  - 源码：line 1012 `method, args, kwargs, output_rank = self.rpc_broadcast_mq.dequeue(indefinite=True)` 确认
- ⑪-4 PASS: `→ :1017-1021 getattr(self.worker, method)(*args, **kwargs)`
  - 源码：line 1017 `func = getattr(self.worker, method)`；line 1021 `output = func(*args, **kwargs)` 确认

### 第三段：父进程 collective_rpc

- ⑫-1 PASS: `core.py:293 self.model_executor.determine_available_memory() → abstract.py:147 collective_rpc("determine_available_memory")`
  - 源码：core.py:293 + abstract.py:147 均确认
- ⑫-2 PASS: `Worker 侧：gpu_worker.py:461 Worker.determine_available_memory`
  - 源码：line 461 `def determine_available_memory(self) -> int:` 确认
- ⑫-3 PASS: `→ :501-505 memory_profiling(...) 上下文中 model_runner.profile_run()`
  - 源码：line 501 `with memory_profiling(...)` + line 505 `self.model_runner.profile_run()` 确认
- ⑫-4 PASS: `→ :545-548 available = requested_memory - non_kv_cache_memory - ...`
  - 源码：line 545-548 `self.available_kv_cache_memory_bytes = self.requested_memory - profile_result.non_kv_cache_memory - cudagraph_memory_estimate_applied` 确认

- ⑬-1 PASS: `core.py:326 self.model_executor.initialize_from_config(kv_cache_configs) → abstract.py:120 collective_rpc("initialize_from_config")`
  - 源码：core.py:326 + abstract.py:120 均确认
- ⑬-2 PASS: `Worker 侧：gpu_worker.py:651 Worker.initialize_from_config → :666 self.model_runner.initialize_kv_cache(kv_cache_config)`
  - 源码：line 651 + line 666 均确认

- ⑭-1 PASS: `core.py:328 self.model_executor.compile_or_warm_up_model() → abstract.py:124 collective_rpc("compile_or_warm_up_model")`
  - 源码：core.py:328 + abstract.py:122-124 均确认（方法体在 :122，collective_rpc 调用在 :124）
- ⑭-2 PASS: `Worker 侧：gpu_worker.py:680 Worker.compile_or_warm_up_model`
  - 源码：line 680 `def compile_or_warm_up_model(self) -> CompilationTimes:` 确认
- ⑭-3 PASS: `→ :709 model_runner._dummy_run(...)` / `→ :718 model_runner.capture_model()`
  - 源码：line 709 + line 718 均确认

## 未能修复（需读者确认）

无残留问题。

## 统计

总边数: 44 | PASS: 43 | FIXED: 1 | 残留: 0
