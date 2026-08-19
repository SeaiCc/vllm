# 第4章：入口与 API 层

> 一句话：vLLM 提供三大入口（LLM 离线、OpenAI API Server、CLI），它们最终都收敛到 Engine Core，本章追踪请求从用户到引擎的完整路径。

## 涉及文件

| 文件 | 行数 | 职责 |
|------|------|------|
| `vllm/entrypoints/llm.py` | ~916 | LLM 类：离线推理的主入口，generate() / encode() / chat() |
| `vllm/entrypoints/openai/api_server.py` | ~804 | OpenAI 兼容 API 服务器：FastAPI 路由、请求转发 |
| `vllm/entrypoints/cli/serve.py` | ~408 | CLI `vllm serve` 命令：解析参数、启动 API Server |
| `vllm/entrypoints/chat_utils.py` | ~2057 | Chat 消息格式转换：OpenAI messages → prompt tokens |
| `vllm/entrypoints/openai/dp_supervisor.py` | ~557 | DP Supervisor：数据并行模式下的多 API Server 管理 |

## 关键问题（带着这些问题读）

1. `LLM.generate()` 的同步接口内部是如何驱动异步引擎的？
2. OpenAI API Server 如何处理 streaming（SSE）响应？数据从 Engine 到 HTTP chunk 的路径？
3. `vllm serve` 启动时，API Server 进程与 Engine Core 进程是如何建立 ZMQ 通信的？
4. 数据并行（DP）模式下，多个 API Server 如何做负载均衡？请求如何路由到不同的 Engine Core？

## 调用链概览

```
用户侧:
  LLM(model="...").generate(prompts)     # 离线
  curl http://localhost:8000/v1/chat/...  # 在线

离线路径:
  LLM.generate() → LLMEngine → EngineCoreClient (同进程)
    → EngineCore.step()

在线路径:
  vllm serve → api_server.py: create_app()
    → FastAPI routes → AsyncLLM
      → EngineCoreClient (ZMQ) → EngineCore (独立进程)
```

## 官方文档参考

- `docs/design/arch_overview.md` — Entrypoints 一节
- `docs/serving/online_serving/` — 在线服务配置

## 详细笔记

> 阅读会话记录：
> - 2026-08-17 session: `pending` — 已核实"LLM.generate() 离线推理单进程路径"主调用栈并产出三行格式；InprocClient 路径一路到底

### 调用链：LLM.generate("Hello") 离线推理 → EngineCore.step() 调度执行

用户调用 `LLM(model).generate(["Hello"])` 进入离线推理。从 `generate()` 开始，经 `_run_completion` 分两阶段：先通过 `_render_and_add_requests` 逐条预处理并向引擎注册请求；再通过 `_run_engine` 循环驱动 `LLMEngine.step()`，每步依次从 EngineCore 取输出、经 OutputProcessor 解码拼装为 `RequestOutput`。全程同步调用，无异步断点。

本链追踪 InprocClient 路径（`VLLM_ENABLE_V1_MULTIPROCESSING=0`），EngineCore 在同一进程内直接调用。默认生产环境 `VLLM_ENABLE_V1_MULTIPROCESSING=1` 时走 SyncMPClient，EngineCore 运行在独立进程，LLMEngine 通过 ZMQ 发送请求、后台线程接收输出——那是跨进程边界，不在本条同步调用链上。

#### 源码调用栈（原始链路，贴着嵌套结构）

```
入口：用户代码 → LLM.generate(prompts)                    llm.py:414
│
│ ── 阶段1：参数校验 + 委托 _run_completion ──
│
generate()                                                 llm.py:414
 └→ _run_completion()                                      offline_utils.py:326（定义）
      │                                                    llm.py:468 真调用点
      │
      │ ── 阶段1a：注册请求 ──
      │
      ├→ _add_completion_requests()                        offline_utils.py:290（定义）
      │    │                                               offline_utils.py:340 真调用点
      │    └→ _render_and_add_requests()                   offline_utils.py:523（定义）
      │         │                                          offline_utils.py:308 真调用点
      │         └→ _add_request(prompt, params)            offline_utils.py:552（定义）
      │              │                                     offline_utils.py:535 真调用点（循环内）
      │              └→ llm_engine.add_request()           llm_engine.py:218（定义）
      │                   │                                offline_utils.py:565 真调用点
      │                   ├→ input_processor.process_inputs()  input_processor.py:244（定义）
      │                   │                                llm_engine.py:251 真调用点
      │                   │    └→ 校验参数 + 拆分 encoder/decoder + 构造 EngineCoreRequest
      │                   │
      │                   ├→ output_processor.add_request() output_processor.py:525（定义）
      │                   │                                llm_engine.py:276 真调用点
      │                   │    └→ 创建 RequestState 并注册到 request_states 字典
      │                   │
      │                   └→ engine_core.add_request()     core_client.py:327（InprocClient 定义）
      │                        │                           llm_engine.py:278 真调用点
      │                        ├→ engine_core.preprocess_add_request()  core.py:965（定义）
      │                        │    │                      core_client.py:328 真调用点
      │                        │    └→ Request.from_engine_core_request()  构造内部 Request
      │                        │
      │                        └→ engine_core.add_request(req)  core.py:435（定义）
      │                             │                      core_client.py:329 真调用点
      │                             └→ scheduler.add_request(request)  core.py:475
      │
      │ ── 阶段2：驱动引擎执行 ──
      │
      └→ _run_engine(output_type, use_tqdm)                offline_utils.py:573（定义）
           │                                               offline_utils.py:349 真调用点
           │  while llm_engine.has_unfinished_requests():  offline_utils.py:594
           │
           └→ llm_engine.step()                            llm_engine.py:298（定义）
                │                                          offline_utils.py:595 真调用点
                │
                ├→ engine_core.get_output()                core_client.py:319（InprocClient 定义）
                │    │                                     llm_engine.py:306 真调用点
                │    └→ engine_core.step_fn()              core.py:580（step 定义）
                │         │                                core_client.py:320 真调用点
                │         ├→ scheduler.schedule()          core.py:591
                │         ├→ model_executor.execute_model() core.py:592
                │         ├→ future.result()               core.py:598  ← 同步等待模型执行完成
                │         └→ scheduler.update_from_output() core.py:605
                │
                └→ output_processor.process_outputs()      output_processor.py:589（定义）
                     │                                     llm_engine.py:313 真调用点
                     └→ 逐请求：解码 token → 检查停止条件 → 构造 RequestOutput
```

#### 三行格式（每步：做什么 / 调用链 / 补充）

```
① generate：校验 runner_type 为 "generate"，委托 _run_completion
   vllm/entrypoints/llm.py:468 generate → offline_utils.py:326 _run_completion
   ── generate 只做守卫检查和默认 SamplingParams，实际工作全在 mixin

② _run_completion：先注册请求，再驱动引擎执行
   offline_utils.py:340 _add_completion_requests → :349 _run_engine
   ── 两阶段串行：add 完所有请求后才开始 step 循环

③ _render_and_add_requests：逐条预处理 prompt 并注册到引擎
   offline_utils.py:308 _render_and_add_requests → :535 _add_request
   ── 循环体内先 _preprocess_cmpl_one 再 _add_request，逐条而非批量

④ _add_request → LLMEngine.add_request：设 FINAL_ONLY、生成 request_id、进入引擎
   offline_utils.py:565 _add_request → llm_engine.py:218 add_request
   ── SamplingParams.output_kind 强制设为 FINAL_ONLY（离线只要最终结果）

⑤ LLMEngine.add_request：InputProcessor 构造 EngineCoreRequest → OutputProcessor 注册状态 → EngineCore 入队
   llm_engine.py:251 add_request → input_processor.py:244 process_inputs
   llm_engine.py:276 → output_processor.py:525 add_request
   llm_engine.py:278 → core_client.py:327 engine_core.add_request
   ── EngineCoreRequest 是序列化传输用的数据载体，前端据此创建 RequestState 管理输出拼接，后端据此创建 Request 管理调度与显存分配。
   ── n>1 时表示需要生成多个不同输出，展开为多个 child request

⑥ InprocClient.add_request → EngineCore.add_request：预处理后加入 Scheduler
   core_client.py:328 preprocess_add_request → core.py:979 Request.from_engine_core_request
   core_client.py:329 → core.py:435 add_request → :475 scheduler.add_request
   ── InprocClient 是同进程直调；SyncMPClient 则序列化后经 ZMQ 发送 vllm/v1/engine/core_client.py:907

⑦ _run_engine：while 循环驱动 LLMEngine.step() 直到所有请求完成
   回到②，offline_utils.py:594 _run_engine → :595 llm_engine.step
   ── 每次 step 可能产出多个 finished RequestOutput，tqdm 实时更新吞吐速度

⑧ LLMEngine.step：从 EngineCore 取输出 → OutputProcessor 解码为 RequestOutput
   llm_engine.py:306 step → core_client.py:319 get_output（→ core.py:580 step）
   llm_engine.py:313 → output_processor.py:589 process_outputs
   ── EngineCore.step 内部：scheduler.schedule 选出执行请求，分配 KV cache block，组装batch; executor.execute_model 送入 GPU 执行  forward 产出 token; scheduler.update_from_output 追加 token 判断结束、释放block

⑨ EngineCore.step：调度 → 执行 → 更新，一轮迭代的核心
   core.py:591 step → scheduler.schedule → :592 executor.execute_model → :598 future.result → :605 scheduler.update_from_output
   ── 返回 EngineCoreOutputs 字典（按 DP rank 索引）参考 vllm/v1/core/sched/scheduler.py:1665 返回；
   ── InprocClient 取 key=0 vllm/v1/engine/core_client.py:322
```

#### self.output_processor 如何根据输入创建 RequestState
`output_processor.add_request(request)` 用 `EngineCoreRequest` 中的信息创建 `RequestState`，主要初始化三个组件：

1. **`IncrementalDetokenizer`** — 后续每收到一个 token id，用它增量拼接成文本
2. **`LogprobsProcessor`** — 后续收到 logprobs 数据时用它累积和格式化
3. **`RequestOutputCollector`（queue）** — 产出的 `RequestOutput` 放入此队列，调用方从中取结果

其余为辅助状态：`prompt_len` 区分 prefill/decode 阶段，`stream_interval` 控制流式输出频率，`is_prefilling` 跟踪当前阶段。所有字段只依赖请求本身的信息，不需要推理结果——`RequestState` 是预先创建好的空容器，等 `step()` 产出 token 后再增量填充。

> 源码位置：`vllm/v1/engine/output_processor.py:129` `RequestState.__init__`

#### `LLM.generate()` 的同步接口内部是如何驱动推理的？

`LLM.generate()` 在 `_add_completion_requests` 中逐条调用 `LLMEngine.add_request` 入队，然后在 `_run_engine` 中用 `while has_unfinished_requests` 循环同步调用 `LLMEngine.step()`，每次完成一轮 schedule → forward → update，直到所有请求生成完毕。离线场景下全程同步（`InprocClient` 同进程直调），无异步。

> 源码位置：`vllm/entrypoints/offline_utils.py:594` `_run_engine`


#### RequestOutputKind 与 streaming 路径

`RequestOutputKind` 是 `SamplingParams` 上的枚举字段，存入 `RequestState.output_kind`，在 `RequestState.make_output()` 中控制每次 step 的输出行为：

- **`FINAL_ONLY`**：中间 step 返回 None，仅请求完成时生成完整 `RequestOutput`。离线 `LLM` 场景使用。
- **`DELTA`**：每次只返回自上次以来新增的 token（通过 `sent_tokens_offset` 跟踪偏移）。API server 流式场景使用。
- **`CUMULATIVE`**：每次返回从头到当前的全部 token。默认值。

> 生效位置：`vllm/v1/engine/output_processor.py:286-290` `RequestState.make_output`

**在线 streaming 完整路径：**

```
1. HTTP 请求 stream=true
   → ChatCompletionRequest.to_sampling_params() 设置 output_kind=DELTA
     （chat_completion/protocol.py:732）

2. serving.create_chat_completion()
   → engine_client.generate() 返回 AsyncGenerator[RequestOutput]
   → 传入 chat_completion_stream_generator()

3. AsyncLLM.generate() 内部：
   → add_request() 注册请求，拿到 RequestOutputCollector（queue）
   → 后台 output_handler 从 EngineCore 拉取输出，经 OutputProcessor 处理后
     放入 queue（DELTA 模式下每次只放增量 token）
   → generate() 的 while 循环从 queue 中 yield 每个 RequestOutput
     （async_llm.py:604-614）

4. chat_completion_stream_generator()
   → async for 迭代 yield 的 RequestOutput
   → 每个 delta 转换成 SSE 格式的 JSON chunk
   → FastAPI StreamingResponse 以 text/event-stream 发给客户端
     （chat_completion/api_router.py:74）
```

**离线场景对比：** `_add_request` 强制覆盖 `output_kind=FINAL_ONLY`（`offline_utils.py:561`），`_run_engine` 的 `step()` 只在请求完成时收到非 None 输出，无流式逻辑。

#### `vllm serve` 启动时，API Server 进程与 Engine Core 进程是如何建立 ZMQ 通信的？

**InprocClient（离线 LLM 场景）**：不用 ZMQ。`self.engine_core` 直接是 `EngineCore` 实例，同进程方法调用。

**MPClient / AsyncMPClient（在线 vllm serve 场景）**：通过 ROUTER-DEALER 模式跨进程通信，建立过程：

1. **客户端 bind**：`MPClient.__init__` 创建 `zmq.ROUTER` socket 并 bind 到地址（`core_client.py:589-594`）
2. **启动 EngineCore 子进程**：通过 `launch_core_engines()` 将地址传给子进程（`core_client.py:609-610`）
3. **服务端 connect**：EngineCore 的 input 线程创建 `zmq.DEALER` socket 并 connect 到客户端地址（`core.py:1657-1658`）
4. **握手**：EngineCore 通过 DEALER 发送 ready 消息（`core.py:1686`），客户端 ROUTER 逐个收齐所有 engine 的 ready 后确认建立完成（`core_client.py:654-672`）

建立完成后，请求通过 `_send_input()` 经 ROUTER socket 发出，EngineCore 的 input 线程从 DEALER socket 收到后放入 `input_queue`，主循环从队列取出执行。

#### 数据并行（DP）模式下，多个 API Server 如何做负载均衡？请求如何路由到不同的 Engine Core？



## 反馈给规划Agent

- [ ] 骨架文件涉及文件列表缺少 `vllm/entrypoints/offline_utils.py`（`OfflineInferenceMixin`，LLM 的 `_run_completion` / `_run_engine` / `_add_request` 等核心方法均定义于此，是离线路径的实际主干）
- [ ] 骨架文件涉及文件列表缺少 `vllm/v1/engine/llm_engine.py`（LLMEngine 类，LLM 与 EngineCore 之间的桥梁层，`add_request` / `step` 定义于此）
- [ ] 骨架文件涉及文件列表缺少 `vllm/v1/engine/core_client.py`（EngineCoreClient 及其子类 InprocClient / SyncMPClient / AsyncMPClient，决定同进程/多进程通信模式）
- [ ] 骨架文件涉及文件列表缺少 `vllm/v1/engine/input_processor.py` 和 `vllm/v1/engine/output_processor.py`（请求的序列化入口和输出的解码出口）
- [ ] `vllm/entrypoints/openai/dp_supervisor.py` 在骨架中列出但与本章"从用户到引擎的请求路径"主题关联较弱，建议移至独立的 DP 章节或在本章标注为延伸阅读
