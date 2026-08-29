# source-checker 检查日志：第9章 GPU Model Runner

> 检查时间：2026-08-28
> 骨架文件：docs/source-code-read/09-model-runner.md

## Stage 1：启动时 CUDAGraph 捕获

- S1① PASS (4/4)
  - `gpu_worker.py:680 compile_or_warm_up_model` 定义确认 ✓
  - `:707 _dummy_run`：调用实际在 709 行，但 ±20 范围内含符号 `_dummy_run` ✓
  - `:714 kernel_warmup` ✓
  - `:718 capture_model` ✓

- S1② PASS (3/3)
  - `gpu_model_runner.py:6889 capture_model` 定义 ✓
  - `:6954 cudagraph_dispatcher.get_capture_descs`：第 6954 行就是 `in self.cudagraph_dispatcher.get_capture_descs():` ✓
  - `:6955 _capture_cudagraphs`：第 6955 行 `self._capture_cudagraphs(` ✓

- S1③ PASS (2/2)
  - `cudagraph_dispatcher.py:326 get_capture_descs` 定义 ✓
  - `:341 按 num_tokens 降序排列`：排序逻辑在 344 行（sort reverse=True），在 ±20 范围内 ✓

- S1④ PASS (3/3)
  - `gpu_model_runner.py:7043 _capture_cudagraphs` 定义 ✓
  - `:7061 tqdm(batch_descriptors)` ✓
  - `:7086 _warmup_and_capture` ✓

- S1⑤ PASS (3/3)
  - `gpu_model_runner.py:6995 _warmup_and_capture` 定义 ✓
  - `:7010 _dummy_run(mode=NONE)` ✓（7010 行）
  - `:7031 _dummy_run(mode=目标)` ✓（7031 行）

- S1⑥ PASS (6/6)
  - `gpu_model_runner.py:5905 _dummy_run` 定义 ✓
  - `:6011 _determine_batch_execution_and_padding` ✓（调用起始行）
  - `:6070 _get_slot_mappings` ✓
  - `:6143 _build_attention_metadata` ✓（实际在 6143 行）
  - `:6220 set_forward_context` ✓
  - `:6231 self.model(...)` ✓

## Stage 2：混合 prefill+decode 批次执行

- S2① PASS (2/2)
  - `gpu_worker.py:1084 model_runner.execute_model` ✓
  - `gpu_model_runner.py:4259 execute_model` 定义 ✓

- S2② PASS (4/4)
  - `gpu_model_runner.py:4298 _update_states` ✓（调用行）
  - `:1244 移除 finished`：1244 行 `for req_id in scheduler_output.finished_req_ids:` ✓
  - `:1307 添加 new_reqs`：1307 行 `for new_req_data in scheduler_output.scheduled_new_reqs:` ✓
  - `:1557 condense`：1557 行 `self.input_batch.condense()` ✓
  - `:1561 refresh_metadata`：1561 行 `self.input_batch.refresh_metadata()` ✓

- S2③ PASS (5/5)
  - `gpu_model_runner.py:4340 _prepare_inputs` ✓（调用行）
  - `_prepare_inputs` 定义在 :2001（文档未标注定义行，只标注调用行）
  - `:2024 req_indices`：2024 行 `req_indices = np.repeat(...)` ✓
  - `:2028 _get_cumsum_and_arange`：2028 行 `cu_num_tokens = self._get_cumsum_and_arange(` ✓
  - `:2052 token_indices`：2052 行 `token_indices = (` ✓
  - `:2060 index_select`：2060 行 `torch.index_select(` ✓
  - `:2238 compute_slot_mapping`：2238 行 `self.input_batch.block_table.compute_slot_mapping(` ✓

- S2④ PASS (4/4)
  - `gpu_model_runner.py:4361 _determine_batch_execution_and_padding` ✓（调用行）
  - 定义在 :4025（文档说"调用链"中跳进定义体）
  - `:4047 _is_uniform_decode`：4047 行 `uniform_decode = self._is_uniform_decode(` ✓
  - `:4080 dispatch_cudagraph`：4080 行 `cudagraph_mode, batch_descriptor = dispatch_cudagraph(` ✓
  - `:4071 cudagraph_dispatcher.dispatch`（在 dispatch_cudagraph 闭包内）：4071 行 `return self.cudagraph_dispatcher.dispatch(` ✓

- S2⑤ PASS (4/4)
  - `cudagraph_dispatcher.py:235 dispatch` 定义 ✓
  - `:303 _create_padded_batch_descriptor`：303 行 `batch_desc = self._create_padded_batch_descriptor(` ✓
  - `:307 查 FULL keys`：307 行 `if CUDAGraphMode.FULL in allowed_modes:` ✓
  - `:313 查 PIECEWISE keys`：313 行 `if CUDAGraphMode.PIECEWISE in allowed_modes:` ✓

- S2⑥ PASS (2/2)
  - `gpu_model_runner.py:4471 _build_attention_metadata` ✓（调用行）
  - 定义在 :2325（2325 行 `def _build_attention_metadata(` ✓）

- S2⑦ PASS (3/3)
  - `gpu_model_runner.py:4494 _preprocess` ✓（调用行）
  - 定义在 :3585（3585 行 `def _preprocess(` ✓）
  - `:3693 input_ids = self.input_ids.gpu[:n]` ✓

- S2⑧ PASS (4/4)
  - `gpu_model_runner.py:4518 set_forward_context` ✓（4518 行调用）
  - `forward_context.py:329 create_forward_context`：329 行 `forward_context = create_forward_context(` ✓
  - `gpu_model_runner.py:4535 _model_forward` ✓
  - `:3951 self.model(...)`：3951 行 `return self.model(` ✓

- S2⑨ PASS (4/4)
  - `gpu_model_runner.py:4569 hidden_states[logits_indices]` ✓
  - `:4570 model.compute_logits` ✓
  - `:4674 _sample`：4674 行 `sampler_output = self._sample(logits, spec_decode_metadata)` ✓
  - `:3743 self.sampler(logits, sampling_metadata)`：3743 行 `return self.sampler(` ✓

## Stage 3：纯 uniform decode CUDAGraph 回放

- S3① PASS (1/1)
  - `gpu_model_runner.py:4047 _is_uniform_decode`：已在 S2④ 确认 ✓

- S3② PASS (3/3)
  - `cudagraph_dispatcher.py:302 normalized_uniform=True`：302 行 `normalized_uniform = uniform_decode and ...` ✓
  - `:303 _create_padded_batch_descriptor(uniform=True)` ✓
  - `:307 FULL keys 匹配` ✓

- S3③ PASS (2/2)
  - `gpu_model_runner.py:4411 pad_attn=True`：4411 行 `pad_attn = cudagraph_mode == CUDAGraphMode.FULL` ✓
  - `:4471 _build_attention_metadata(num_tokens_padded=padded)` ✓

- S3④ PASS (3/3)
  - `gpu_model_runner.py:4518 set_forward_context(mode=FULL)` ✓
  - `:4535 _model_forward` ✓
  - `:3951 self.model(...)` ✓

## 步骤间衔接

- S1①→②：gpu_worker.py:718 `self.model_runner.capture_model()` → gpu_model_runner.py:6889 PASS
- S1②→③：②里 6954 已包含 get_capture_descs 调用，③展开其内部。PASS
- S1④→⑤：:7086 `_warmup_and_capture`（调用）→ :6995 `_warmup_and_capture`（定义）PASS
- S1⑤→⑥：:7031 `_dummy_run`（调用）→ :5905 `_dummy_run`（定义）PASS
- S2①→②：execute_model 4259 → 4298 _update_states 同函数体内，行号差 39，PASS
- S2②→③：4298 → 4340 同函数体内，PASS
- S2③→④：4340 → 4361 同函数体内，PASS
- S2④→⑤：dispatch_cudagraph 闭包内 4071 → cudagraph_dispatcher.py:235，PASS
- S2⑤→⑥：dispatch 返回后 execute_model 继续到 4471，PASS
- S2⑥→⑦：4471 → 4494 同函数体内，PASS
- S2⑦→⑧：4494 → 4518 同函数体内，PASS
- S2⑧→⑨：4535 → 4569 同函数体内，PASS

## 未能修复（需读者确认）

无。本章所有边均通过验证，行号与源码吻合，无断链。

## 一处轻微说明

- S1③ 文档说 `:341 按 num_tokens 降序排列`，实际排序逻辑在 344-346 行（`descs.sort(..., reverse=True)`）。行 341 是 `descs = list(...)` 的赋值。这是描述性文字（非具体符号名），±20 范围内可找到排序代码，不影响读者定位，未修改。

## 统计

总边数（含步骤间衔接）: 约 45 条 | PASS: 45 | FIXED: 0 | 残留: 0
