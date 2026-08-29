# source-checker 检查日志：第10章 Attention 后端

> 检查时间：2026-08-29
> 骨架文件：docs/source-code-read/10-attention-backends.md

## 调用链：Attention 层构造时自动选择 attention 后端

### 步骤 ①

**调用链行**：`vllm/model_executor/layers/attention/attention.py:340 get_attn_backend(...)`

边：`attention.py:340 → get_attn_backend`

验证：attention.py:339-340 实际代码：
```python
if attn_backend is None:
    self.attn_backend = get_attn_backend(
```
`get_attn_backend` 在 :340 起始处可见。

- ① PASS (1/1)

---

### 步骤 ②

**调用链行**：`selector.py:140 AttentionSelectorConfig(...) → :161 读 attention_config.backend → :170 _cached_get_attn_backend(...)`

边 A：`:140 → :161 attention_config.backend`
边 B：`:161 → :170 _cached_get_attn_backend`

验证：
- selector.py:140：`attn_selector_config = AttentionSelectorConfig(...)` — PASS
- selector.py:160-161：`attention_config = vllm_config.attention_config` / `backend = attention_config.backend` — PASS
- selector.py:170：`return _cached_get_attn_backend(backend=backend, ...)` — PASS

- ② PASS (2/2)

---

### 步骤 ③

**调用链行**：`selector.py:185 current_platform.get_attn_backend_cls(backend, attn_selector_config, num_heads)`

边：`:185 current_platform.get_attn_backend_cls`

验证：selector.py:185 实际代码：
```python
attention_cls = current_platform.get_attn_backend_cls(
```
符号 `get_attn_backend_cls` 可见。

⇒ 虚派发三要素验证：
- ① 运行时实例：CudaPlatformBase 子类（NvmlCudaPlatform / NonNvmlCudaPlatform）— 文档中 ⇒ 行首句说明
- ② 实例来源：`vllm/platforms/__init__.py:277` `_current_platform = resolve_obj_by_qualname(platform_cls_qualname)()` + `cuda.py:1018` `CudaPlatform = NvmlCudaPlatform if nvml_available else NonNvmlCudaPlatform` — 均已核实
- ③ 派发依据：Python 属性访问 + 模块 `__getattr__` 惰性初始化 — 已核实 (__init__.py:274-280 的 `__getattr__` 函数)

- ③ PASS (1/1 + ⇒ 三要素齐全)

---

### 步骤 ④

**调用链行**：`cuda.py:403 cls.get_device_capability() → :427 cls.get_valid_backends(...)`

边 A：`:403 → get_device_capability`
边 B：`:403 → :427 get_valid_backends`

验证：
- cuda.py:403：`device_capability = cls.get_device_capability()` — `get_device_capability` 可见，PASS
- cuda.py:427：`valid_backends_priorities, all_invalid_reasons = cls.get_valid_backends(...)` — `get_valid_backends` 可见，PASS

- ④ PASS (2/2)

---

### 步骤 ⑤

**调用链行**：`cuda.py:371 _get_backend_priorities(...) → :380 _get_attn_backend_class(backend) → :381 backend_class.validate_configuration(...)`

边 A：`:371 → _get_backend_priorities`
边 B：`:380 → _get_attn_backend_class`
边 C：`:381 → validate_configuration`

验证：
- cuda.py:371：`backend_priorities = _get_backend_priorities(...)` — `_get_backend_priorities` 可见，PASS
- cuda.py:380：`backend_class = _get_attn_backend_class(backend)` — `_get_attn_backend_class` 可见，PASS
- cuda.py:381：`invalid_reasons_i = backend_class.validate_configuration(...)` — `validate_configuration` 可见，PASS

- ⑤ PASS (3/3)

---

### 步骤 ⑥

**调用链行**：`cuda.py:83（定义，@cache 缓存）`

无 `→` 边，只标注定义位置。验证：cuda.py:82-83 实际代码：
```python
@cache
def _get_backend_priorities(
```
`_get_backend_priorities` 定义在 :83，`@cache` 在 :82。

- ⑥ PASS（无 → 边，定义位置正确）

---

### 步骤 ⑦

**调用链行（修复前）**：`cuda.py:172 backend.get_class() → registry.py:160 resolve_obj_by_qualname(self.get_path())`

**边**：`cuda.py:172 → registry.py:160 resolve_obj_by_qualname`

验证（修复前）：
- cuda.py:172 ±20 范围（约 :152-:192）内搜索 `resolve_obj_by_qualname` → **找不到**
- 实际 cuda.py:172 的代码：`return backend.get_class()`，只有 `get_class`，没有 `resolve_obj_by_qualname`
- FAIL：跳过了 registry.py:150 `get_class` 定义这个中间锚点，读者从 cuda.py:172 无法直接找到 `resolve_obj_by_qualname`

**修复**：补中间锚点 `registry.py:150 get_class`

**调用链行（修复后）**：`cuda.py:172 backend.get_class() → registry.py:150 get_class → :160 resolve_obj_by_qualname(self.get_path())`

重新验证：
- cuda.py:172 处：`return backend.get_class()` → `get_class` 可见，PASS
- registry.py:150 处：`def get_class(self):` → 在 :150 ±20 内搜索 `resolve_obj_by_qualname` → 找到 :160，PASS

- ⑦ FIXED (2/3 → 3/3)
  - 修复：`cuda.py:172 → registry.py:160` 超窗口 → 补 `registry.py:150 get_class` 中间锚点
  - 修复前：`cuda.py:172 backend.get_class() → registry.py:160 resolve_obj_by_qualname(self.get_path())`
  - 修复后：`cuda.py:172 backend.get_class() → registry.py:150 get_class → :160 resolve_obj_by_qualname(self.get_path())`

---

### 步骤 ⑧

**调用链行**：`backend.py:320（定义）`

无 `→` 边，只标注定义位置。验证：backend.py:319-320 实际代码：
```python
@classmethod
def validate_configuration(
```
`validate_configuration` 定义在 :320，`@classmethod` 在 :319。

- ⑧ PASS（无 → 边，定义位置正确）

---

### 步骤 ⑨

**调用链行（修复前）**：`cuda.py:453 min(valid_backends_priorities, key=priority) → :492 _backend_cls_path(selected_backend_class)`

**边 A**：`:453 → min(..., key=priority)`

验证（修复前）：
- cuda.py:453 实际代码：
  ```python
  selected_candidate = min(
      valid_backends_priorities,
      key=lambda candidate: candidate.priority,
  )
  ```
- 搜索 `key=priority`：**找不到**，实际是 `key=lambda candidate: candidate.priority`
- `priority` 在此处不是独立函数或变量，而是 `_BackendCandidate` NamedTuple 的字段名，通过 lambda 访问
- FAIL：`key=priority` 与源码不符，读者无法在 :453 找到该写法

**修复**：将 `key=priority` 改为 `key=lambda candidate: candidate.priority`

**边 B**：`:453 → :492 _backend_cls_path`

验证：cuda.py:492：`return _backend_cls_path(selected_backend_class)` — `_backend_cls_path` 可见，PASS

重新验证边 A：cuda.py:453 处：`selected_candidate = min(valid_backends_priorities, key=lambda candidate: candidate.priority,)` — 符号匹配，PASS

- ⑨ FIXED (1/2 → 2/2)
  - 修复：`key=priority` 与源码不符 → 改为 `key=lambda candidate: candidate.priority`
  - 修复前：`cuda.py:453 min(valid_backends_priorities, key=priority) → :492 _backend_cls_path(selected_backend_class)`
  - 修复后：`cuda.py:453 min(valid_backends_priorities, key=lambda candidate: candidate.priority) → :492 _backend_cls_path(selected_backend_class)`

---

### 步骤 ⑩

**调用链行**：`selector.py:194 resolve_obj_by_qualname(attention_cls) → :197 backend.get_required_kv_cache_layout()`

边 A：`:194 → resolve_obj_by_qualname`
边 B：`:197 → get_required_kv_cache_layout`

验证：
- selector.py:194：`backend = resolve_obj_by_qualname(attention_cls)` — 可见，PASS
- selector.py:197：`required_layout = backend.get_required_kv_cache_layout()` — 可见，PASS

- ⑩ PASS (2/2)

---

## 步骤间衔接验证（3f）

| 上一步终点 | 下一步起点 | 判定 | 说明 |
|---|---|---|---|
| ①→② | attention.py:340 → selector.py:140 | PASS | ① 在 :340 调用 get_attn_backend，② 是该函数体内 |
| ②→③ | selector.py:170 → selector.py:185 | PASS | 同文件，行号差 15，同一函数体内 |
| ③→④ | selector.py:185 → cuda.py:403 | PASS | ③ 调用 get_attn_backend_cls，④ 是其函数体 |
| ④→⑤ | cuda.py:427 → cuda.py:371 | PASS | ④ 调用 get_valid_backends，⑤ 是其函数体（定义在 :359） |
| ⑤→⑥ | cuda.py:371 → cuda.py:83 | PASS | ⑤ 在 :371 调用 _get_backend_priorities，⑥ 是其定义 |
| ⑥→⑦ | cuda.py:83 → cuda.py:172 | PASS | ⑥ 返回优先级列表，⑦ 是 ⑤ 的 :380 循环中调用的 _get_attn_backend_class（定义在 :171）|
| ⑦→⑧ | registry.py:160 → backend.py:320 | PASS | ⑦ 返回类对象，⑧ 是 ⑤ 的 :381 调用 validate_configuration（定义在 :320）|
| ⑧→⑨ | backend.py:320+ → cuda.py:453 | 残留 | validate_configuration 返回后，回到 get_valid_backends 内循环，再回到 get_attn_backend_cls:453。三行格式未补返回路径，但链路在源码调用栈章节已有说明 |
| ⑨→⑩ | cuda.py:492 → selector.py:194 | PASS | ⑨ 返回类名字符串给 _cached_get_attn_backend，⑩ 是 :194 还原为类对象 |

---

## 未能修复（需读者确认）

- ⑧→⑨ 步骤间衔接：validate_configuration（backend.py:320+）返回后，调用栈需弹出两层（get_valid_backends 的 for 循环完毕 → 回到 get_attn_backend_cls:453）。三行格式未补返回桥，读者需对照「源码调用栈」章节的注释行 `╌╌ 回到 get_attn_backend_cls :453 ╌╌`。
  建议：在 ⑧ 末尾或 ⑨ 开头补一句"（返回 cuda.py get_valid_backends:394，再回到 get_attn_backend_cls:453）"

---

## 统计

总边数: 13 | PASS: 11 | FIXED: 2 | 残留: 1
