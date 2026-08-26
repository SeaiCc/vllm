# source-checker 检查日志：第7章 KV Cache 管理

> 检查时间：2026-08-26
> 骨架文件：docs/source-code-read/07-kv-cache-management.md

## 调用链 A

- A① FAIL (2/3 edges)
  - FAIL: `kv_cache_utils.py:685 request_block_hasher → :718 hash_block_tokens`
    源码 :685 是函数定义行 `def request_block_hasher(request: Request) -> list[BlockHash]:`，`hash_block_tokens` 在 :718，超出 ±20 窗口（685+20=705）
    断链类型：符号不在 ±20 范围内（应将锚点改为函数体内调用处，如 :718 处附近）

- A② PASS (3/3 edges)

- A③ PASS (1/1 edges，含1条指回②)

- A④ PASS (3/3 edges，含1条指回②)

- A⑤ FAIL (3/4 edges)
  - FAIL: `block_pool.py:293 _insert_block_hash → :622 set_block_hash`
    源码 :293 是调用处 `self._insert_block_hash(block_hash_with_group_id, blk, num_tokens=num_hash_tokens)`，`set_block_hash` 在函数定义内部的 :622，超出 ±20 窗口（293+20=313）
    断链类型：跨函数体跳转，锚点 :293 是调用方，:622 是被调用函数内部；应将锚点改为 _insert_block_hash 定义处（:607）

- A⑥ FAIL (1/2 edges)
  - FAIL: `kv_cache_manager.py:565 allocate_slots(request, num_new_tokens=1) ⇒ 同②虚派发链`
    源码 kv_cache_manager.py:565 实际为空行（:564 是 `self.coordinator.cache_blocks(...)`，:566 是 `return self.create_kv_cache_blocks(new_blocks)`）；`allocate_slots` 的调用处在 `scheduler.py:565`，文件名写错
    断链类型：文件名/行号错误（应为 `scheduler.py:565 kv_cache_manager.allocate_slots`）

## 调用链 B

- B① FAIL (0/2 edges)
  - FAIL: `kv_cache_manager.py:262 coordinator.find_longest_cache_hit → single_type_kv_cache_manager.py:734 block_pool.get_cached_block`
    源码 :262 是 `self.coordinator.find_longest_cache_hit(request.block_hashes, max_cache_hit_length)`，`get_cached_block` 不在 ±20 范围（跨文件跳转中略过了 UnitaryKVCacheCoordinator 中转，应用 ⇒ 标出虚派发）
    断链类型：跨文件多级跳转压缩为 →，读者无法直接从 :262 看到 `get_cached_block`
  - FAIL: `single_type_kv_cache_manager.py:734 block_pool.get_cached_block → block_pool.py:217 cached_block_hash_to_block.get_one_block`
    源码 :734 是 `cached_block = block_pool.get_cached_block(block_hash, kv_cache_group_ids)`，`get_one_block` 在 block_pool.py:217（`get_cached_block` 函数体内部），不在 ±20 范围
    断链类型：跨文件跳入函数内部，→ 应改为两步：`→ block_pool.py:198 get_cached_block → :217 get_one_block`

- B② FAIL (1/2 edges)
  - FAIL: `single_type_kv_cache_manager.py:269 block_pool.touch(new_computed_blocks) → block_pool.py:713 free_block_queue.remove(block)`
    源码 :269 是 `self.block_pool.touch(new_computed_blocks)`，`free_block_queue.remove` 在 block_pool.py:714（`touch` 函数体内），跨文件且不在 ±20 范围
    断链类型：跨文件跳入函数内部，缺少中间锚点 `block_pool.py:702 touch`

- B③ PASS (1/1 edges)

- B④ FAIL (0/1 edges)
  - FAIL: `kv_cache_manager.py:543 coordinator.allocate_new_blocks → :564 cache_blocks`
    源码 :543 是 `new_blocks = self.coordinator.allocate_new_blocks(...)`，:564 是 `self.coordinator.cache_blocks(...)`，两者相差 21 行，刚好超出 ±20 窗口（543+20=563 < 564）
    断链类型：行号差 21，超出检查窗口 1 行

## 调用链 C

- C① FAIL (2/4 edges)
  - FAIL: `block_pool.py:666 _maybe_evict_cached_block → :585 cached_block_hash_to_block.pop`
    源码 :666 是 `self._maybe_evict_cached_block(block)`，:585 在 `_remove_cached_block_hashes` 函数内部（从 _maybe_evict_cached_block 再间接调用），且 :585 < :666（跳转反向），不在 ±20 范围（666-20=646 > 585）
    断链类型：跨两级函数跳转（_maybe_evict_cached_block → _remove_cached_block_hashes → :585 pop），锚点与目标行号均在不同函数内
  - FAIL: `block_pool.py:589 block.reset_hash → :668 ref_cnt = 1`
    源码 :589 是 `block.reset_hash()`，:668 是 `block.ref_cnt += 1`（在 `get_new_blocks` 中），两者属于不同函数，且相差 79 行，远超 ±20
    断链类型：跨函数跳转，`_remove_cached_block_hashes` 和 `get_new_blocks` 是完全不同的代码路径

- C② FAIL (2/3 edges)
  - FAIL: `single_type_kv_cache_manager.py:527 block_pool.free_blocks(reversed(blocks)) → block_pool.py:731 ref_cnt -= 1`
    源码 :527 是 `self.block_pool.free_blocks(reversed(self.pop_blocks_for_free(request_id)))`，`ref_cnt` 在 block_pool.py:731（`free_blocks` 函数体内），跨文件不在 ±20 范围
    断链类型：跨文件跳入函数内部，缺少中间锚点 `block_pool.py:719 free_blocks`

- C③ FAIL (0/2 edges)
  - FAIL: `scheduler.py:577 preempted_req = max(...) → scheduler.py:620 _free_request_blocks(preempted_req)`
    源码 scheduler.py:620 实际为 `break`（循环终止语句），而非 `_free_request_blocks` 调用；实际抢占路径为 :612 `self._preempt_request(preempted_req, ...)` → `_preempt_request` 函数内部 :1285 `self._free_request_blocks(request)`
    断链类型：行号错误（:620 是 break，`_free_request_blocks` 实际在 :1285）
  - FAIL: `scheduler.py:620 _free_request_blocks → kv_cache_manager.free`
    建立在前序错误行号之上，:620 无 `_free_request_blocks`，连锁失效
    断链类型：前序边行号错误导致连锁失效

## 调用链 D

- D① FAIL (1/2 edges)
  - FAIL: `kv_cache_coordinator.py:877 HybridKVCacheCoordinator → :589 verify_and_split_kv_cache_groups`
    源码 `HybridKVCacheCoordinator` 在 :891 实例化，:589 是 `__init__` 内部调用 `self.verify_and_split_kv_cache_groups()`；从 :877（或 :891）的 ±20 范围（871-911）找不到 `verify_and_split_kv_cache_groups`，该调用在 :589 即完全不同的区域
    断链类型：跨构造函数跳入 __init__ 内部，应在中间标注 `HybridKVCacheCoordinator.__init__` 锚点

- D② FAIL (1/3 edges)
  - FAIL: `kv_cache_coordinator.py:727 while True 循环 → :766 find_longest_cache_hit`
    源码 :727 是 `while True:`，:766 是 `hit_blocks, _new_hit_length = manager_cls.find_longest_cache_hit(...)`，相差 39 行，超出 ±20（727+20=747 < 766）
    断链类型：行号差 39，超出检查窗口
  - FAIL: `kv_cache_coordinator.py:766 MambaManager.find_longest_cache_hit → :792 收敛则 break`
    源码 :766 是 `find_longest_cache_hit(...)` 调用，:792 是 `if curr_hit_length >= hit_length: break`，相差 26 行，超出 ±20（766+20=786 < 792）
    断链类型：行号差 26，超出检查窗口

- D③ N/A（第二行无 → / ⇒ 边）

- D④ PASS (1/1 edges)

## 高频断链模式

1. **跨文件跳入函数内部**（B①, B②, C②）：`文件A:行 funcA → 文件B:内部行 funcB`，读者在文件A看到调用，但右侧锚点是被调函数的*内部*行，缺少 `文件B:定义行 funcB` 的过渡锚点
2. **行号超窗口（差值 21-39）**（A⑤, B④, C①②, D②）：锚点与目标行号差超过 ±20，连续赋值/语句块被压缩
3. **行号/文件名错误**（A⑥, C③）：`kv_cache_manager.py:565` 应为 `scheduler.py:565`；`scheduler.py:620` 应为 `:612 _preempt_request`（再到 :1285 `_free_request_blocks`）

## 统计

- 边级别：22 PASS / 37 边（59%）
- 调用链 A：13/16 | B：2/6 | C：4/9 | D：3/6
