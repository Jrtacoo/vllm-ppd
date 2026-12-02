"""Check actual vLLM free-list invariants for selective cache recycling."""
import threading

from phase12_scheduler import TraceScheduler
from vllm.v1.core.block_pool import BlockPool


class Manager:
    pass


def main():
    pool = BlockPool(40, True, 16)
    blocks = pool.get_new_blocks(12)
    for i,b in enumerate(blocks):
        b.block_hash = bytes([i+1])*32
        pool.cached_block_hash_to_block.insert(b.block_hash,b)
    # One independently active request and eleven completed cached blocks.
    pool.free_blocks(blocks[1:])
    observer = TraceScheduler.__new__(TraceScheduler)
    observer.kv_cache_manager = Manager()
    observer.kv_cache_manager.block_pool = pool
    observer._figure2_lock = threading.Lock()
    observer._figure2_records = []
    entries = [(b.block_id,b.block_hash) for b in blocks[3:6]]
    original_count = pool.get_num_free_blocks()
    future_hashes = [(b,b.block_hash) for b in blocks[6:]]
    observer._recycle(entries,'test','test')
    free = pool.free_block_queue.get_all_free_blocks()
    assert len(free)==original_count==len(set(b.block_id for b in free))
    assert all(b.ref_cnt==0 for b in free)
    assert set(b.block_id for b in free[:3])==set(i for i,h in entries)
    assert all(b.block_hash==h for b,h in future_hashes)
    assert blocks[0].ref_cnt==1 and blocks[0] not in free
    for b in free:
        assert b.prev_free_block.next_free_block is b
        assert b.next_free_block.prev_free_block is b
    allocated = pool.get_new_blocks(3)
    assert set(b.block_id for b in allocated)==set(i for i,h in entries)
    # A stale completion snapshot cannot touch a newly allocated block.
    observer._recycle(entries,'stale','test')
    assert all(b.ref_cnt==1 for b in allocated)
    try:
        observer._recycle([(blocks[0].block_id,blocks[0].block_hash)],'active','test')
    except AssertionError:
        pass
    else:
        raise AssertionError('Active cached block was recycled')
    print('PASS: idle-only recycle; future history preserved; free-list integrity; stale-ID and active-block guards')


if __name__=='__main__':main()
