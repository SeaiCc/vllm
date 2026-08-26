# 第7章：KV Cache 管理

> 一句话：KV Cache 管理是 vLLM 的核心创新（PagedAttention），本章覆盖 Block 分配/回收、前缀缓存的哈希匹配、LRU 淘汰、以及多层 KV Cache 类型支持。

## 涉及文件

| 文件 | 行数 | 职责 |
|------|------|------|
| `vllm/v1/core/kv_cache_utils.py` | ~2335 | KV Cache 工具函数：哈希计算、Block 管理数据结构（KVCacheBlock） |
| `vllm/v1/core/kv_cache_manager.py` | ~885 | KVCacheManager：顶层管理器，协调多个 SingleTypeKVCacheManager |
| `vllm/v1/core/single_type_kv_cache_manager.py` | ~1942 | 单类型 KV Cache 管理：allocate / free / get_computed_blocks |
| `vllm/v1/core/block_pool.py` | ~830 | BlockPool：Block 对象池 + 双向链表 Free Queue |
| `vllm/v1/core/kv_cache_coordinator.py` | ~903 | KV Cache 协调器：混合 KV Cache 类型（如 Hybrid Model）的协调 |

## 关键问题（带着这些问题读）

1. KVCacheBlock 的哈希是如何计算的？parent hash + block tokens + extra hash 的链式结构如何保证唯一性？
2. 前缀缓存命中时，`get_computed_blocks()` 的查找路径是什么？命中后如何"touch"避免被淘汰？
3. Free Queue 的双向链表设计为什么比 Python deque 更优？O(1) 移动中间元素的场景是什么？
4. Block 淘汰（eviction）时，为什么 freed blocks 按倒序加入 free queue？
5. Hybrid 模型（如 Jamba，混合 Attention + Mamba）的 KV Cache 如何协调？

## 本次阅读校准

> source-profiler 于 2026-08-25 访谈生成，供 source-reader 定制文档

- Q 主力语言/Python 熟悉度？ → A Python 为主，熟内存/GC（可直接用引用计数、dataclass、GC 等 Python 术语，无需类比其它语言）
- Q 学本章重心？（设计思想 / 底层执行 / 改代码 / 面试） → A 设计思想 + 底层执行（两者都要）
- Q 产出深度？ → A **逐行搞懂主线实现**
- Q 4 个核心机制熟悉度（哈希链 / 命中+touch / FreeQueue / allocate+watermark+evict）？ → A 仅 **FreeQueue 双向链表已熟**（可少讲，一句带过 fake head/tail 哨兵 + O(1) 摘除即可）；其余三个**都要展开逐行讲**
- Q Hybrid 多类型协调深度？ → A **需要逐行搞懂**（Attention+Mamba/滑窗，用户明确要深入）
- Q 平时使用疑问？ → A 三个都想解答：①前缀共享怎么命中省算 ②显存不足/抢占怎么发生 ③num_blocks/block_size 怎么定
- Q 本章主线场景？（候选：①共享前缀命中 ②显存打满 eviction ③Hybrid 分配 ④从零分配+decode） → A **「先 4 再 1 再 2」**：递进三段主线——先场景4（新请求从零 prefill 逐 block 写满入哈希表 + decode 每步追加 slot），再场景1（请求B 带相同前缀进来命中复用），再场景2（free queue 见底触发 evict/抢占）
- Q [Block 哈希链] 解释切入？ → A **字段-防冲突角度**：逐字段拆 hash=f(parent_hash, tokens, extra_keys)，讲每个字段防的是什么误命中（parent_hash 防前缀不同、tokens 是内容指纹、extra_keys 防 LoRA/多模态/cache salt 撞车）
- Q [Hybrid 协调] 解释切入？ → A **直接讲源码方法**：直读 HybridKVCacheCoordinator 的 find_longest_cache_hit 怎么遍历各 group、allocate 怎么分发到各 SingleTypeKVCacheManager，看调用栈和对象字段

→ 给 reader 的落地建议：
- **主线用递进三段**：case4 从零分配+decode 增长（建立 block 分配/写满入哈希表/decode 追加的基本盘）→ case1 请求B 共享前缀命中（串起哈希链→find_longest_cache_hit→touch→allocate 复用）→ case2 显存打满 eviction（free queue 见底→popleft 取到 cached block→evict 从哈希表移除→不够则抢占）。三段共用同一套请求上下文，逐行建调用栈。
- **逐行深度覆盖**：Block 哈希链、前缀命中+touch、allocate+watermark+evict、**Hybrid 协调**——这四块都要逐行核实调用栈，不可略。
- **FreeQueue 可轻讲**：用户已熟双向链表，fake head/tail 哨兵 + O(1) 摘除 + free 倒序维持 LRU 一句点到即可，不必逐行铺陈链表指针操作。
- **哈希链按字段-防冲突讲**：逐字段说清各防什么误命中，用户 Python 熟、不需要 Git 类比。
- **Hybrid 直接上源码**：不绕类比，直读 HybridKVCacheCoordinator 方法与调用栈；但要顺带交代「为何需要协调」（Attention 随长度增长 vs Mamba 常数状态，block 语义不同却共享同一显存池）一句即可。
- **三个使用疑问都要在主线中就地解答**：case1 回答前缀共享命中省算、case2 回答显存不足/抢占、并在 allocate/watermark 处补一句 num_blocks 由 gpu_memory_utilization 换算、block_size 从何而来。
- 术语层面：Python 通用术语直接用；vLLM 内部晦涩标识符（如 ref_cnt、BlockHashWithGroupId、KVCacheGroup、cache salt）首次出现点一句作用。

## 调用链概览

```
新请求到达:
  Scheduler.schedule()
    → KVCacheManager.get_computed_blocks(request)
      → 哈希匹配 → 返回已计算的 block 列表
    → KVCacheManager.allocate_slots(request, num_new_tokens)
      → touch computed blocks (增加 ref_cnt, 从 free queue 移除)
      → pop free queue head → 如果是 cached block 则 evict
      → 如果 block 写满 → 加入 cache_blocks 哈希表

请求完成:
  KVCacheManager.free(request)
    → 减少 ref_cnt → ref_cnt=0 的 block 加入 free queue 尾部（倒序）
```

## 官方文档参考

- `docs/design/prefix_caching.md` — 前缀缓存的完整设计文档，包含数据结构、操作流程和端到端示例
- `docs/design/paged_attention.md` — PagedAttention 原始论文的内核实现说明（历史文档）
- `docs/design/hybrid_kv_cache_manager.md` — 混合 KV Cache 管理器设计

## 详细笔记

> 阅读会话记录：
> - 2026-08-25 session: `a7c3f2e1` — 完成递进三段主线（从零分配→前缀命中→显存淘汰）+ Hybrid 协调全四段调用栈与三行格式

本章按校准要求采用**递进三段主线**：先追踪一个新请求从零分配 block 直到 decode 增长并写入哈希表（Case 4），然后追踪一个相同前缀的请求 B 命中复用（Case 1），最后追踪显存打满时的淘汰机制（Case 2）。第四段补充 Hybrid 模型（Attention + Mamba）的协调逻辑。

三段共用同一套请求上下文，逐层核实调用栈。以标准 full-attention 模型、prefix caching 已开启、单 KV cache group 为基本假设。

---

### 前置：Block 哈希链的字段与防冲突设计

哈希在 `Request.__init__` 创建时立即计算（:211 `update_block_hashes`），每填满一个 `hash_block_size` 大小的 block 就调一次 `hash_block_tokens`（kv_cache_utils.py:576）。

**`hash_block_tokens` 签名**（kv_cache_utils.py:576）：
```python
hash_block_tokens(hash_function, parent_block_hash, curr_block_token_ids, extra_keys)
```
输出 = `hash_function((parent_block_hash, curr_block_token_ids_tuple, extra_keys))`。

逐字段防冲突：
- **`parent_block_hash`**：上一个 block 的哈希（第一个 block 用全局随机种子 `NONE_HASH`）。防两个前缀不同但当前 block 内容相同的请求误命中——因为父哈希不同，即使当前 token 完全相同，最终哈希也不同。
- **`curr_block_token_ids`**：当前 block 内的 token ID 序列。这是内容指纹本体。
- **`extra_keys`**：由 `generate_block_hash_extra_keys`（:538）组装，包含 LoRA adapter 名（`_gen_lora_extra_hash_keys`，:497）、多模态输入标识 + 偏移（`_gen_mm_extra_hash_keys`，:430）、cache_salt（仅第一个 block）、prompt_embeds 哈希。防不同 LoRA / 不同图片 / 不同 cache salt 的请求共享 block。

**`BlockHashWithGroupId`**（kv_cache_utils.py:49）：`BlockHash + group_id.to_bytes(4)` 拼接的 bytes，确保不同 KV cache group 的同内容 block 不会撞到同一个哈希表条目。

---

### 调用链 A：新请求从零 prefill 分配 block + decode 追加 slot

场景：请求 A 首次到达，prompt 16 个 token，block_size=16，无任何前缀缓存命中。Scheduler 调度它做 prefill，之后每步 decode 一个 token。

#### 源码调用栈（原始链路）

```
入口：Scheduler._schedule_waiting_requests
│
├── scheduler.py:761 kv_cache_manager.get_computed_blocks(request)
│    └→ KVCacheManager.get_computed_blocks          kv_cache_manager.py:230（定义）
│         :251 prefix_cache_lookup_enabled → True
│         :262 coordinator.find_longest_cache_hit(request.block_hashes, max_hit)
│         └→ UnitaryKVCacheCoordinator.find_longest_cache_hit   kv_cache_coordinator.py:486
│              :491 single_type_managers[0].find_longest_cache_hit(...)
│              └→ FullAttentionManager.find_longest_cache_hit   single_type_kv_cache_manager.py:682
│                   :705 resolve_block_hashes(...)             kv_cache_utils.py:2305
│                   :733 for block_hash in full_block_hashes:
│                        :734 block_pool.get_cached_block(block_hash, group_ids)
│                        └→ BlockPool.get_cached_block          block_pool.py:198
│                             :217 cached_block_hash_to_block.get_one_block(...)
│                             → 返回 None（首次无命中）
│              → 返回 (([],), 0, 0)  ← hit_length=0, 无命中
│
├── scheduler.py:968 kv_cache_manager.allocate_slots(request, num_new_tokens=16, ...)
│    └→ KVCacheManager.allocate_slots               kv_cache_manager.py:345（定义）
│         :456 num_local_computed_tokens = 0
│         :505 coordinator.remove_skipped_blocks(...)  ← full attn 无 skip，空操作
│         :511 coordinator.get_num_blocks_to_allocate(...)
│         │    └→ KVCacheCoordinator.get_num_blocks_to_allocate   kv_cache_coordinator.py:130
│         │         :181 manager.get_num_blocks_to_allocate(...)
│         │         └→ SingleTypeKVCacheManager.get_num_blocks_to_allocate  single_type_kv_cache_manager.py:144
│         │              :178 num_required_blocks = cdiv(16, 16) = 1
│         │              :192 num_req_blocks = 0（新请求）
│         │              → 返回 1
│         :524 available = block_pool.get_num_free_blocks() - reserved
│         :526 required_blocks(=1) <= available → 通过
│         :530-531 new_computed_blocks 为空，跳过 allocate_new_computed_blocks
│         :543 coordinator.allocate_new_blocks(request_id, num_tokens=16, ...)
│         │    └→ KVCacheCoordinator.allocate_new_blocks         kv_cache_coordinator.py:238
│         │         :263 manager.allocate_new_blocks(request_id, 16, 16)
│         │         └→ SingleTypeKVCacheManager.allocate_new_blocks  single_type_kv_cache_manager.py:330
│         │              :359 req_blocks = req_to_blocks[request_id]  ← []
│         │              :360 num_required_blocks = cdiv(16, 16) = 1
│         │              :361 num_new_blocks = 1 - 0 = 1
│         │              :365 block_pool.get_new_blocks(1)
│         │              └→ BlockPool.get_new_blocks              block_pool.py:647
│         │                   :661 free_block_queue.popleft_n(1)
│         │                   └→ FreeKVCacheBlockQueue.popleft_n  kv_cache_utils.py:273
│         │                        （从链表头摘下第一个 block）
│         │                   :666 _maybe_evict_cached_block(block)  ← 新 block 无 hash，不淘汰
│         │                   :668 block.ref_cnt += 1  ← ref_cnt: 0→1
│         │              :366 req_blocks.extend(new_blocks)
│         │              → 返回 [KVCacheBlock(id=X)]
│         :552-553 enable_caching=True, delay=False → 进入 cache 逻辑
│         :560 num_tokens_to_cache = min(0+16, 16) = 16
│         :564 coordinator.cache_blocks(request, 16)
│         │    └→ KVCacheCoordinator.cache_blocks              kv_cache_coordinator.py:273
│         │         :284 manager.cache_blocks(request, 16, retention_interval=None)
│         │         └→ SingleTypeKVCacheManager.cache_blocks    single_type_kv_cache_manager.py:427
│         │              :445 num_cached_blocks = 0
│         │              :446 num_full_blocks = 16 // 16 = 1
│         │              :448 0 < 1 → 继续
│         │              :467 block_pool.cache_full_blocks(request, blocks, 0, 1, 16, group_id=0, ...)
│         │              └→ BlockPool.cache_full_blocks         block_pool.py:225
│         │                   :271 遍历 new_full_blocks[0]:
│         │                        :277 block_hash = block_hashes[0]（请求创建时已算好）
│         │                        :278 num_hash_tokens = 16
│         │                        :281 block_hash_with_group_id = make_block_hash_with_group_id(hash, 0)
│         │                        :293 _insert_block_hash(block_hash_with_group_id, blk, num_tokens=16)
│         │                        └→ BlockPool._insert_block_hash  block_pool.py:607
│         │                             :621 block.block_hash 为 None
│         │                             :622 block.set_block_hash(hash, num_tokens=16)
│         │                             :627 cached_block_hash_to_block.insert(hash, block)
│         │                             └→ BlockHashToBlockMap.insert  block_pool.py:88
│         │                                  :95 cache[hash] = block  ← 第一次插入
│         │              :477 num_cached_block[request_id] = 1
│         → 返回 KVCacheBlocks(([block],))

╌╌ prefill 完成，进入 decode 循环 ╌╌

decode 每步（running 请求）:
├── scheduler.py:565 kv_cache_manager.allocate_slots(request, num_new_tokens=1)
│    └→ KVCacheManager.allocate_slots               kv_cache_manager.py:345
│         :449 new_computed_blocks = None（running 请求无新前缀命中）
│         :491 num_tokens_need_slot = 0 + 0 + 1 = 17（或 18、19... 每步 +1）
│         :511 coordinator.get_num_blocks_to_allocate(...)
│         │    └→ manager.get_num_blocks_to_allocate
│         │         :194 request_id in num_cached_block → True（快速路径）
│         │         :200 max(cdiv(17,16) - 1, 0) = 1  ← 需要第 2 个 block
│         :543 coordinator.allocate_new_blocks(request_id, 17, 17)
│         │    └→ manager.allocate_new_blocks
│         │         :360 cdiv(17,16) = 2, len(req_blocks)=1, num_new=1
│         │         :365 block_pool.get_new_blocks(1)  ← 分配第 2 个 block
│         :564 coordinator.cache_blocks(request, min(17, request.num_tokens))
│              └→ manager.cache_blocks
│                   :446 num_full_blocks = 17 // 16 = 1
│                   :448 num_cached=1 >= 1 → return ← 第 2 个 block 还没满，不入哈希表
│                   （第 2 个 block 写满 16 token 后才会被 cache_full_blocks 写入哈希表）
```

#### 三行格式

```
① 请求创建时预算哈希链：Request.__init__ 对 prompt 逐 block 计算 block_hash
   request.py:211 update_block_hashes → :268 self._block_hasher(self)
     _block_hasher = 构造参数 block_hasher（:210 赋值，:75 形参定义）
     ⇒ 追谁传的：core.py:979 Request(..., self.request_block_hasher)
       self.request_block_hasher = core.py:227 get_request_block_hasher() 返回闭包
     → kv_cache_utils.py:685 request_block_hasher（闭包体）→ :705 while True → :718 hash_block_tokens
   ── hash = f(parent_hash, token_ids, extra_keys)；链式结构保证每个 hash 唯一标识其整段前缀

② get_computed_blocks：查前缀缓存，首次全 miss → hit_length=0
   kv_cache_manager.py:262 self.coordinator.find_longest_cache_hit
     ⇒ UnitaryKVCacheCoordinator   〔:152 get_kv_cache_coordinator → :878 单group〕
   kv_cache_coordinator.py:491 self.single_type_managers[0].find_longest_cache_hit
     ⇒ FullAttentionManager        〔:106 get_manager_for_kv_cache_spec + registry :1857→:1884〕
   single_type_kv_cache_manager.py:734 → block_pool.get_cached_block → None → :735 break → :739 hit_length=0

③ allocate_slots - 容量检查：需几个 block vs free queue 剩余
   kv_cache_manager.py:511 coordinator.get_num_blocks_to_allocate
     ⇒ 同②虚派发链（Unitary → FullAttentionManager，未覆写用基类）
   single_type_kv_cache_manager.py:178 cdiv(num_tokens, block_size) = 1
   ── watermark_blocks 此处生效（见末尾「补充：num_blocks 和 block_size 从何而来」）

④ allocate_slots - 实际分配：从 free queue 头部取 block
   kv_cache_manager.py:543 coordinator.allocate_new_blocks  ⇒ 同②虚派发链
   single_type_kv_cache_manager.py:365 → block_pool.get_new_blocks
   block_pool.py:661 free_block_queue.popleft_n → :668 block.ref_cnt = 1

⑤ cache_blocks：block 写满后注册到哈希表
   kv_cache_manager.py:564 coordinator.cache_blocks  ⇒ 同②虚派发链
   single_type_kv_cache_manager.py:467 → block_pool.cache_full_blocks
   block_pool.py:293 _insert_block_hash → :607（定义）→ :622 set_block_hash → :627 insert(hash, block)
   ── 只有整块写满才入表：single_type_kv_cache_manager.py:446 num_full_blocks = num_tokens // block_size
      :448 num_cached >= num_full → return（没有新满块就跳过，不走到 :467）

⑥ decode 追加 slot：running 请求走快速路径
   scheduler.py:565 → kv_cache_manager.py:345 allocate_slots
     :511 coordinator.get_num_blocks_to_allocate  ⇒ 同②虚派发链
   single_type_kv_cache_manager.py:194 快速路径 → :200 max(cdiv(N+1, bs) - len(blocks), 0)
   ── 第 2 个 block 写满后才由 ⑤ 注册入哈希表
```

#### 涉及长度变量

kv_cache_manager.py:get_computed_blocks
- `max_cache_hit_length`(:260)：最多能命中的 token 数 = request.num_tokens - 1（全命中也留最后 1 token 重算 logits）

kv_cache_manager.py:allocate_slots
- `num_new_tokens`(:348)：本次新到的 token 数（prefill = prompt 长度，decode = 1）
- `num_new_computed_tokens`(:349)：本次前缀缓存新命中的 token 数
- `num_local_computed_tokens`(:456)：累计本地缓存命中 token 数 = request.num_computed_tokens + num_new_computed_tokens

single_type_kv_cache_manager.py:get_num_blocks_to_allocate
- `num_required_blocks`(:178)：请求需要的 block 总数 = cdiv(num_tokens, block_size)

single_type_kv_cache_manager.py:allocate_new_blocks
- `num_new_blocks`(:361)：要新分配的 block 数 = num_required_blocks - len(req_blocks)

single_type_kv_cache_manager.py:cache_blocks
- `num_full_blocks`(:446)：已写满的 block 数 = num_tokens // block_size
- `num_cached_blocks`(:445)：已注册到哈希表的 block 数；num_cached >= num_full 时跳过不入表

block_pool.py:BlockPool
- `num_free_blocks`：free queue 中空闲 block 数（含可淘汰的 cached block）

---

### 调用链 B：请求 B 带相同前缀命中复用

场景：请求 B 的 prompt 前 16 个 token 与请求 A 完全相同（后面追加了不同内容）。请求 A 已完成 prefill 且其第 1 个 block 已在哈希表中。请求 B 到达时做前缀缓存查找。

#### 源码调用栈（原始链路）

```
入口：Scheduler._schedule_waiting_requests → 请求 B
│
├── scheduler.py:761 kv_cache_manager.get_computed_blocks(request_B)
│    └→ KVCacheManager.get_computed_blocks          kv_cache_manager.py:230
│         :260 max_cache_hit_length = request_B.num_tokens - 1
│         :262 coordinator.find_longest_cache_hit(request_B.block_hashes, max_hit)
│         └→ UnitaryKVCacheCoordinator.find_longest_cache_hit   kv_cache_coordinator.py:486
│              :491 FullAttentionManager.find_longest_cache_hit(...)
│              └→ FullAttentionManager.find_longest_cache_hit   single_type_kv_cache_manager.py:682
│                   :733 for block_hash in full_block_hashes:
│                        :734 block_pool.get_cached_block(block_hash, [0])
│                        └→ BlockPool.get_cached_block          block_pool.py:198
│                             :214 make_block_hash_with_group_id(hash, 0)
│                             :217 cached_block_hash_to_block.get_one_block(hash_with_gid)
│                             └→ BlockHashToBlockMap.get_one_block  block_pool.py:61
│                                  :65 blocks = cache.get(key) → 命中！返回 KVCacheBlock
│                        :737 computed_blocks[0].append(cached_block)
│                   :739 hit_length = 1 * 16 = 16
│                   → 返回 (([block_A_0],), 16)  ← 命中 1 个 block，16 tokens
│         :295 blocks = create_kv_cache_blocks(computed_blocks)
│         → 返回 (KVCacheBlocks, 16, 0)
│
├── scheduler.py:968 kv_cache_manager.allocate_slots(request_B, num_new_tokens, 
│                        num_new_computed_tokens=16, new_computed_blocks=KVCacheBlocks)
│    └→ KVCacheManager.allocate_slots               kv_cache_manager.py:345
│         :449 new_computed_block_list = new_computed_blocks.blocks
│         :456 num_local_computed_tokens = 0 + 16 = 16
│         :530-531 new_computed_block_list 非空 → 进入 allocate_new_computed_blocks
│         :537 coordinator.allocate_new_computed_blocks(...)
│         │    └→ KVCacheCoordinator.allocate_new_computed_blocks  kv_cache_coordinator.py:192
│         │         :223 manager.add_local_computed_blocks(request_id, [block_A_0], 16, 0)
│         │         └→ SingleTypeKVCacheManager.add_local_computed_blocks  single_type_kv_cache_manager.py:232
│         │              :255 req_blocks = req_to_blocks[request_B_id]  ← []
│         │              :268 enable_caching=True → block_pool.touch(new_computed_blocks)
│         │              └→ BlockPool.touch                      block_pool.py:702
│         │                   :713 block.ref_cnt == 0? → 看情况：
│         │                        若请求 A 已 free 且 block 在 free queue 中（ref_cnt=0），
│         │                        :714 free_block_queue.remove(block) ← O(1) 从链表中间摘除
│         │                   :715 block.ref_cnt += 1  ← ref_cnt 变为 1（或 2 若 A 仍持有）
│         │              :278 req_blocks.extend([block_A_0])  ← 请求 B 也指向 block_A_0
│         │              :282 num_cached_block[request_B_id] = 1
│         :543 coordinator.allocate_new_blocks(...)  ← 为 B 的后续新 token 分配新 block
│         :564 coordinator.cache_blocks(...)
│         → 返回新分配的 blocks
```

**前缀共享如何省算**：请求 B 的前 16 个 token 不需要重新做 prefill 计算。`get_computed_blocks` 返回 `num_new_computed_tokens=16`，Scheduler 将 `num_computed_tokens` 设为 16，prefill 只需计算 B 的第 17 个 token 开始的部分。block_A_0 的 KV cache 数据在 GPU 显存上被两个请求共享，`ref_cnt` 跟踪引用数以防误回收。

#### 三行格式

```
① find_longest_cache_hit：逐 block 查哈希表，找到最长前缀命中
   kv_cache_manager.py:262 self.coordinator.find_longest_cache_hit
     ⇒ 同调用链 A② 虚派发链（Unitary → FullAttentionManager）
   single_type_kv_cache_manager.py:734 → block_pool.get_cached_block
     → block_pool.py:198 get_cached_block（定义）→ :217 get_one_block → 命中
   ── 链式哈希保证：只要第 i 个 block 未命中，第 i+1 个必定不命中（parent_hash 不同）

② touch（升引用计数 + 移出 free queue）：防止命中的 block 被淘汰
   single_type_kv_cache_manager.py:269 → block_pool.touch(new_computed_blocks)
     → block_pool.py:702 touch（定义）→ :713 if ref_cnt==0: free_block_queue.remove(block)
     → :715 ref_cnt += 1
   ── 这是 FreeKVCacheBlockQueue 双向链表的核心场景：touch 需要 O(1) 从队列中间移除

③ add_local_computed_blocks：将命中 block 加入请求 B 的 block 列表
   single_type_kv_cache_manager.py:278 req_blocks.extend(new_computed_blocks)
     → :282 num_cached_block[request_B_id] = len(req_blocks)
   ── 请求 B 的 req_to_blocks 现在也指向 block_A_0，两个请求共享同一 block 对象

④ allocate_new_blocks + cache_blocks：为 B 的新 token 分配并缓存（同调用链 A 的 ④⑤）
   kv_cache_manager.py:543 coordinator.allocate_new_blocks（顺序执行）:564 cache_blocks
```

#### 涉及 coordinator 及 BlockPool 类方法

**KVCacheCoordinator**（kv_cache_coordinator.py）
- `find_longest_cache_hit`(:369)：查前缀缓存，返回命中的 block 列表和命中长度
- `get_num_blocks_to_allocate`(:130)：算本次请求需要新分配几个 block
- `allocate_new_computed_blocks`(:192)：将命中的 cached block 绑到请求（touch + 加入 req_blocks）
- `allocate_new_blocks`(:238)：从 free queue 分配新 block 给请求
- `cache_blocks`(:273)：将写满的 block 注册到哈希表
- `free`(:290)：释放请求持有的所有 block，归还 free queue
- `remove_skipped_blocks`(:336)：移除滑窗/稀疏注意力跳过的 block（full attn 空操作）

**HybridKVCacheCoordinator 额外方法**
- `verify_and_split_kv_cache_groups`(:601)：按 spec 类型分组，FullAttention 排最前
- `find_longest_cache_hit`(:685)：迭代定点算法，各 group 依次报告命中长度取最短

**BlockPool**（block_pool.py）
- `get_cached_block`(:198)：按 block hash 查哈希表，返回命中的 KVCacheBlock 或 None
- `cache_full_blocks`(:225)：将写满的 block 计算哈希并注册到哈希表
- `get_new_blocks`(:647)：从 free queue 头部取 block，自动淘汰带 hash 的 cached block
- `touch`(:702)：命中 block 的 ref_cnt++，若在 free queue 中则 O(1) 摘除防淘汰
- `free_blocks`(:719)：ref_cnt--，降到 0 时归还 free queue（有 hash 加尾部，无 hash 加头部）
- `get_num_free_blocks`(:799)：返回 free queue 中空闲 block 数
- `_maybe_evict_cached_block`(:679)：popleft 取到带 hash 的 block 时从哈希表移除
- `_remove_cached_block_hashes`(:571)：从哈希表删除 block 的哈希条目并 reset_hash
- `_insert_block_hash`(:607)：将 block 的哈希写入 block 对象并插入哈希表

**BlockHashToBlockMap**（block_pool.py 内部）
- `get_one_block`(:61)：按 hash key 取一个 block（前缀缓存查找的底层）
- `insert`(:88)：将 block 按 hash key 插入缓存字典
- `pop`(:106)：从缓存字典移除指定 block（淘汰时用）


---

### 调用链 C：显存打满触发淘汰与抢占

场景：大量请求占满了 block pool，free_block_queue 接近空。一个新请求 C 到达，allocate_slots 发现空闲块不足。

#### 源码调用栈（原始链路）

```
入口：Scheduler._schedule_waiting_requests → 请求 C

路径 1：淘汰 cached block（free queue 中有带 hash 的 block）
──────────────────────────────────────────────────
│
├── scheduler.py:968 kv_cache_manager.allocate_slots(request_C, ...)
│    └→ KVCacheManager.allocate_slots               kv_cache_manager.py:345
│         :524 available = block_pool.get_num_free_blocks()
│         :526 required_blocks > available → 返回 None（分配失败）
│
│ allocate_slots 返回 None → Scheduler 进入淘汰/抢占循环（注意：下面的淘汰
│ 不是 KVCacheManager 主动做的，而是隐含在 get_new_blocks 的 popleft 中）
│
│ 实际上，当 free_block_queue 中仍有 block（只是那些 block 有 hash / 是 cached 的），
│ free_block_queue.num_free_blocks > 0，get_num_free_blocks 会返回 > 0。
│ allocate_slots 会继续走，在 get_new_blocks 内部自动淘汰：
│
│    block_pool.get_new_blocks(n)                    block_pool.py:647
│         :661 free_block_queue.popleft_n(n)
│              → 从链表头取出 block（LRU 最老的）
│         :666 _maybe_evict_cached_block(block)      block_pool.py:679
│              └→ _remove_cached_block_hashes(block)  block_pool.py:571
│                   :576 block.block_hash is not None → 有哈希
│                   :585 cached_block_hash_to_block.pop(hash, block_id) ← 从哈希表移除
│                   :589 block.reset_hash()  ← 清空 block 的哈希元数据
│              → 返回 True（已淘汰）
│         :668 block.ref_cnt += 1  ← 分配给新请求
│
│ 注意：能被 popleft 的 block 都是 ref_cnt=0 的，即没有任何 running 请求持有。
│ 它们是之前的请求 free 时归还的、但因有 hash 留在 free queue 尾部等待复用的 block。
│ popleft 从队头取，即 LRU 最久未访问的先被淘汰。

路径 2：抢占（free queue 完全为空，连 cached block 都没有）
──────────────────────────────────────────────────
│
├── allocate_slots 返回 None → Scheduler 抢占循环
│    scheduler.py:564-573:
│    while True:
│        new_blocks = kv_cache_manager.allocate_slots(request, ...) 
│        if new_blocks is not None: break
│        # 抢占最低优先级的 running 请求
│        scheduler.py:577-609:
│            preempted_req = ... （按策略选出牺牲者）
│            scheduler.py:620-632:
│            self._free_request_blocks(preempted_req)
│            └→ kv_cache_manager.free(preempted_req)
│                 └→ KVCacheManager.free                 kv_cache_manager.py:568
│                      :579 coordinator.free(request_id)
│                      └→ KVCacheCoordinator.free         kv_cache_coordinator.py:290
│                           :297 manager.free(request_id)
│                           └→ SingleTypeKVCacheManager.free  single_type_kv_cache_manager.py:519
│                                :527 block_pool.free_blocks(reversed(pop_blocks_for_free(...)))
│                                └→ BlockPool.free_blocks    block_pool.py:719
│                                     :731 block.ref_cnt -= 1
│                                     :733 if ref_cnt == 0 and not is_null:
│                                          :737 无 hash → blocks_without_hash
│                                          :738 有 hash → blocks_with_hash
│                                     :741 prepend_n(blocks_without_hash) ← 无 hash 的插队头，先被淘汰
│                                     :742 append_n(blocks_with_hash)     ← 有 hash 的加尾部，LRU 保护
│
│    freed 后再次尝试 allocate_slots → 可能成功
```

**倒序 free 的原因**：free queue 头部是最久未用的（popleft 从头淘汰）。`reversed` 使前缀 block 最后归还、落在尾部，淘汰时最后被回收——前缀复用价值高，留得更久。

#### 三行格式

```
① 隐式淘汰：get_new_blocks 取到带 hash 的 cached block 时自动从哈希表移除
   block_pool.py:661 free_block_queue.popleft_n
     → :666 _maybe_evict_cached_block → :679（定义）
       → :694 _remove_cached_block_hashes → :571（定义）→ :585 cached_block_hash_to_block.pop → :589 reset_hash
   回到 get_new_blocks :668 block.ref_cnt += 1
   ── free queue 中 ref_cnt=0 的 block 既是空闲块也是淘汰候选；popleft 取最久未用的

② 请求 free 归还 block：ref_cnt 减到 0 时 block 重回 free queue
   single_type_kv_cache_manager.py:527 → block_pool.free_blocks(reversed(blocks))
     → block_pool.py:719 free_blocks（定义）→ :731 ref_cnt -= 1
     → :741 无 hash 的 prepend_n（队头，先被淘汰）
     → :742 有 hash 的 append_n（队尾，LRU 保护等待复用）
   ── 倒序 free 使前缀 block（序号靠前）最后归还、位于 queue 末端，淘汰时最后被回收

③ 抢占：allocate_slots 返回 None → Scheduler 选牺牲者 free 其 blocks → 重试 allocate
   scheduler.py:577 preempted_req = max(..., key=priority)
     → :612 _preempt_request(preempted_req) → :1285 _free_request_blocks
     → kv_cache_manager.free → 回到 ②
   ── watermark 机制：kv_cache_manager.py:171 watermark_blocks = int(watermark * num_blocks)
      waiting 请求需额外保留这么多空闲块才能被调度，减少频繁抢占
```

---

### 调用链 D：Hybrid 模型 KV Cache 协调（Attention + Mamba）

场景：一个 Hybrid 模型（如 Jamba），部分层用 FullAttention，部分层用 Mamba（线性注意力）。两种层的 KV cache 语义不同但共享同一个 BlockPool。前缀缓存查找需要两种类型都命中才算命中。

**为何需要协调**：FullAttention 的 block 存储逐 token 的 K/V 对，block 数量随序列长度线性增长；Mamba 的"block"存储递推状态（SSM state），只需要保留最新的一个状态 block（常数空间）。二者 block_size 可能不同，但必须在同一个前缀长度处达成一致的命中边界。

#### 源码调用栈（原始链路）

```
入口：KVCacheManager.__init__
│
├── kv_cache_manager.py:152 coordinator = get_kv_cache_coordinator(...)
│    └→ get_kv_cache_coordinator                     kv_cache_coordinator.py:851
│         :877 len(kv_cache_groups) > 1 → 返回 HybridKVCacheCoordinator
│         └→ HybridKVCacheCoordinator.__init__        kv_cache_coordinator.py:527
│              :541 super().__init__(...)              ← 创建 BlockPool + 各 SingleTypeManager
│              │    └→ KVCacheCoordinator.__init__     kv_cache_coordinator.py:65
│              │         :90 self.block_pool = BlockPool(num_gpu_blocks, ...)
│              │         :106 self.single_type_managers = tuple(
│              │              get_manager_for_kv_cache_spec(...)
│              │              for each kv_cache_group)
│              │         └→ get_manager_for_kv_cache_spec  single_type_kv_cache_manager.py:1836
│              │              :1857 KVCacheSpecRegistry.get_manager_class(spec)
│              │              ← FullAttentionSpec → FullAttentionManager
│              │              ← MambaSpec → MambaManager
│              :589 verify_and_split_kv_cache_groups()
│              └→ HybridKVCacheCoordinator.verify_and_split_kv_cache_groups  :601
│                   :607 遍历 kv_cache_groups，按 spec 类型分组到 attention_groups
│                   :633 sort → FullAttentionSpec 排最前
│                   :641 full_attention_group_id = first.group_ids[0]  ← 记录 full attn 的 group id

前缀查找：find_longest_cache_hit（迭代定点算法）
──────────────────────────────────────────────────
│
├── kv_cache_manager.py:262 coordinator.find_longest_cache_hit(block_hashes, max_hit)
│    └→ HybridKVCacheCoordinator.find_longest_cache_hit  kv_cache_coordinator.py:685
│         :711 hit_length = max_cache_hit_length
│         :727 while True:  ← 迭代定点循环
│              :730 for idx, (spec, group_ids, manager_cls, use_eagle) in attention_groups:
│              │
│              │  第一轮：FullAttention group（排在最前）
│              │    :766 FullAttentionManager.find_longest_cache_hit(
│              │              block_hashes, max_length=hit_length,
│              │              kv_cache_group_ids=[0], ...)
│              │    → 返回 (hit_blocks_fa, fa_hit_length)
│              │    :786 hit_blocks_by_group[0] = hit_blocks_fa
│              │    :788 hit_length_by_group[0] = fa_hit_length
│              │
│              │  第二轮：Mamba group
│              │    :766 MambaManager.find_longest_cache_hit(
│              │              block_hashes, max_length=fa_hit_length,  ← 受 FA 结果约束
│              │              kv_cache_group_ids=[1], ...)
│              │    └→ MambaManager.find_longest_cache_hit  single_type_kv_cache_manager.py:1279
│              │         :1334 从右向左扫描，找到最后一个命中的 state block
│              │         :1341-1345 检查对齐：(i+1)*block_size % alignment_tokens == 0
│              │         :1353 hit_length = (i+1) * block_size
│              │         → 可能返回比 FA 更短的 mamba_hit_length
│              │
│              :792 if curr_hit_length >= hit_length: break  ← 已收敛
│              :794 hit_length = curr_hit_length  ← 缩小上界，重新检查 FA
│              :795 is_simple_hybrid → break  ← 简单混合（1 FA + 1 Other）一轮即收敛
│
│         :798-808 截断 FA blocks 到最终 hit_length
│         :813 num_uncached = longest_hit_length - hit_length  ← FA 命中更多但 Mamba 未缓存的部分
│         → 返回 (cache_hit_blocks, hit_length, num_uncached)

分配：allocate_new_blocks 分发到各 manager
──────────────────────────────────────────────────
│
├── kv_cache_manager.py:543 coordinator.allocate_new_blocks(request_id, num_tokens, ...)
│    └→ KVCacheCoordinator.allocate_new_blocks       kv_cache_coordinator.py:238
│         :262 for manager in single_type_managers:
│              manager.allocate_new_blocks(request_id, num_tokens, num_tokens_main)
│         ← FullAttentionManager: 按 cdiv(N, block_size) 分配 block
│         ← MambaManager（align 模式）: single_type_kv_cache_manager.py:1532
│              :1554 num_required = cdiv(N, block_size) + num_speculative_blocks
│              :1578-1588 跳过的位置填 null_block
│              :1600 num_new_blocks = num_required - len(req_blocks)
│              :1609 block_pool.get_new_blocks(num_new_blocks)

cache_blocks（Hybrid 版本，带 alignment）
──────────────────────────────────────────────────
│
├── kv_cache_manager.py:564 coordinator.cache_blocks(request, num_tokens_to_cache)
│    └→ HybridKVCacheCoordinator.cache_blocks        kv_cache_coordinator.py:652
│         :661 aligned_num_computed_tokens = num_tokens // scheduler_block_size * scheduler_block_size
│         :666 for manager in single_type_managers:
│              manager.cache_blocks(request, aligned_num_computed_tokens, retention_interval)
│         ← FullAttentionManager: cache_full_blocks 常规注册哈希表
│         ← MambaManager: single_type_kv_cache_manager.py:1675
│              :1682 super().cache_blocks(...)
│              :1688 将本步新缓存的 block 加入 cached_blocks_this_step
│              ── Mamba 同一 step 内缓存的 block 不能被同 step 的其他请求命中
│                 （因为 Mamba 状态需要前一个 step 的计算结果，:1464-1471 返回 num_gpu_blocks+1 阻止调度）
```

#### 三行格式

```
① 构造阶段：get_kv_cache_coordinator 根据 group 数选择协调器类型
   kv_cache_coordinator.py:877 len(groups) > 1 → :891 return HybridKVCacheCoordinator(...)
     → :527 HybridKVCacheCoordinator.__init__ → :541 super().__init__ → :589 verify_and_split_kv_cache_groups
   ── verify_and_split：按 spec 类型分组到 attention_groups，FullAttention 排最前

② find_longest_cache_hit（迭代定点）：各 group 依次报告命中长度，取最短
   kv_cache_coordinator.py:685 HybridKVCacheCoordinator.find_longest_cache_hit
   :727 while True: :730 for idx in attention_groups:
     :766 manager_cls.find_longest_cache_hit(block_hashes, max_length=hit_length)
   :788 update hit_length_by_group → :792 收敛则 break；:795 is_simple_hybrid → 一轮即出

③ allocate_new_blocks 分发：coordinator 遍历各 manager，各自按自己的 block_size 分配
   kv_cache_coordinator.py:262 for manager: manager.allocate_new_blocks(...)
   ── MambaManager align 模式：只分配运行态 block + speculative blocks，中间填 null_block
   ── FullAttentionManager：按 cdiv(N, block_size) 常规分配

④ cache_blocks（Hybrid 版）：按 scheduler_block_size 对齐后分发到各 manager
   kv_cache_coordinator.py:661 aligned = N // sched_bs * sched_bs
     → :679 manager.cache_blocks(request, aligned, retention_interval)
   ── Mamba 的 cached_blocks_this_step 机制：同 step 新缓存的 block 阻止同 step 其他请求命中
      （:1464 返回 num_gpu_blocks+1 使 get_num_blocks_to_allocate 判定为"块不够"→ 推迟到下一步）
```

---

### 补充：num_blocks 和 block_size 从何而来

- **block_size**：对应启动参数 `--block-size`（默认 16），存入 `CacheConfig.block_size`，最终通过每层 `get_kv_cache_spec()` 传入 `KVCacheSpec.block_size`
- **num_blocks**：对应 `--gpu-memory-utilization`（默认 0.9），启动时 profiling 算出可用显存 ÷ 每 block 字节 = block 总数，存入 `KVCacheConfig.num_blocks`；可用 `--num-gpu-blocks-override` 直接指定
- **watermark**：对应 `--gpu-memory-utilization` 附近的 `--watermark`（默认 0），`watermark_blocks = int(watermark * num_blocks)`（kv_cache_manager.py:172），预留空闲块减少频繁抢占

## 反馈给规划Agent

- [ ] 骨架的涉及文件缺少 `vllm/v1/request.py`，其中 `Request.block_hashes` 和 `update_block_hashes` 是哈希链的起点，对理解本章必要
- [ ] 骨架的涉及文件缺少 `vllm/v1/core/sched/scheduler.py`（路径已从 `vllm/v1/core/scheduler.py` 移至 `vllm/v1/core/sched/scheduler.py`），其 `_schedule_waiting_requests` 和 `_schedule_running_requests` 是 `get_computed_blocks` / `allocate_slots` / `free` 的唯一调用入口
- [ ] 关键问题 3（FreeQueue 双向链表设计）校准时用户已标为"已熟"，建议降为补充问题而非主问题
