"""Phase12 observer plus explicitly documented experiment cache lifecycle.

FCFS scheduling is inherited unchanged. Only idle prefix-cache blocks belonging
to completed interferers (or unused Full warmups) are recycled preferentially.
No active block or future Append history is invalidated. Compiled vLLM is intact.
"""
import time

from phase10_dense_scheduler import TraceScheduler as Observer


class TraceScheduler(Observer):
    def __init__(self, *args, **kwargs):
        self._p12_warm = {}
        super().__init__(*args, **kwargs)

    def _recycle(self, entries, reason, request_id):
        started = time.perf_counter_ns()
        pool = self.kv_cache_manager.block_pool
        queue = pool.free_block_queue
        recycled = []
        for block_id, original_hash in entries:
            block = pool.blocks[block_id]
            # A reused block must never be touched through an obsolete snapshot.
            if block.block_hash != original_hash or original_hash is None:
                continue
            assert not block.is_null and block.ref_cnt == 0, 'Active/shared block cannot be recycled'
            pool.evict_blocks({block_id})
            assert block.block_hash is None
            queue.remove(block)
            # vLLM 0.13 has no prepend API. Insert a proven-idle block at LRU
            # head so allocation consumes it before unused, future warm caches.
            head = queue.fake_free_list_head
            first = head.next_free_block
            block.prev_free_block = head
            block.next_free_block = first
            head.next_free_block = block
            first.prev_free_block = block
            queue.num_free_blocks += 1
            recycled.append(block_id)
        with self._figure2_lock:
            self._figure2_records.append(dict(kind='cache_recycle', reason=reason,
                request_id=request_id, candidates=len(entries), block_ids=recycled,
                elapsed_us=(time.perf_counter_ns()-started)/1000))

    def add_request(self, request):
        salt = request.cache_salt or ''
        if '/cold/' in salt and '_interferer_' in request.request_id:
            tid, index = salt.rsplit('/cold/', 1)
            batch = int(tid.split('-b')[-1].split('-')[0])
            warm = f'{tid}/history/{batch+int(index)}'
            # Full never reads this warm copy. Remove it before allocating the
            # separate cold copy; this changes cache retention, not computation.
            self._recycle(self._p12_warm.pop(warm, []), 'unused_full_history', request.request_id)
        return super().add_request(request)

    def _free_blocks(self, request):
        role = 'warmup' if '_warmup_' in request.request_id else 'interferer' if '_interferer_' in request.request_id else None
        entries = []
        if role and (role == 'interferer' or request.num_prompt_tokens == 2048):
            groups = self.kv_cache_manager.get_blocks(request.request_id).blocks
            assert len(groups) == 1, 'Phase12 assumes one full-attention KV group'
            entries = [(b.block_id, b.block_hash) for b in groups[0] if not b.is_null]
        super()._free_blocks(request)
        if role == 'warmup' and entries:
            self._p12_warm[request.cache_salt] = entries
        elif role == 'interferer':
            self._recycle(entries, 'finished_interferer', request.request_id)

    def reset_prefix_cache(self, *args, **kwargs):
        result = super().reset_prefix_cache(*args, **kwargs)
        if result:
            self._p12_warm.clear()
        return result

    def schedule(self):
        output = super().schedule()
        started = time.perf_counter_ns()
        pool = self.kv_cache_manager.block_pool
        record = self._figure2_pending[id(output)]
        record['kv_total_blocks'] = pool.num_gpu_blocks
        record['kv_free_blocks_including_idle_prefixes'] = pool.get_num_free_blocks()
        record['kv_active_blocks_excluding_null'] = pool.num_gpu_blocks-pool.get_num_free_blocks()-1
        record['kv_cached_hashes_active_and_idle'] = len(pool.cached_block_hash_to_block)
        record['capture_observer_us'] += (time.perf_counter_ns()-started)/1000
        record['schedule_return_ns'] = time.perf_counter_ns()
        return output
