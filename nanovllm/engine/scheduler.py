from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.enable_chunked_prefill = config.enable_chunked_prefill
        self.speculative_decoding = config.speculative_model is not None and config.num_speculative_tokens > 0
        self.num_speculative_tokens = config.num_speculative_tokens
        self.use_async_scheduling = config.use_async_scheduling
        self.block_manager = BlockManager(
            config.num_kvcache_blocks,
            config.kvcache_block_size,
            num_draft_blocks=config.num_draft_kvcache_blocks,
            speculative_decoding=self.speculative_decoding,
            num_speculative_tokens=self.num_speculative_tokens
        )
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        if self.enable_chunked_prefill:
            return self._chunked_prefill_schedule()
        else:
            return self._default_schedule()

    def _default_schedule(self) -> tuple[list[Sequence], bool]:
        # prefill
        scheduled_seqs = []
        num_seqs = 0
        num_batched_tokens = 0
        while self.waiting and num_seqs < self.max_num_seqs:
            seq = self.waiting[0]
            if num_batched_tokens + len(seq) > self.max_num_batched_tokens or not self.block_manager.can_allocate(seq):
                break
            num_seqs += 1
            self.block_manager.allocate(seq)
            num_batched_tokens += len(seq) - seq.num_cached_tokens
            seq.status = SequenceStatus.RUNNING
            self.waiting.popleft()
            self.running.append(seq)
            scheduled_seqs.append(seq)
            seq.num_tokens_to_process = len(seq) - seq.num_processed_tokens
        if scheduled_seqs:
            return scheduled_seqs, True

        # decode
        while self.running and num_seqs < self.max_num_seqs:
            seq = self.running.popleft()
            
            can_schedule = True
            while not self.block_manager.can_append(seq, extra_tokens=1):
                seq_preempted = self._pop_preempt_candidate()
                if seq_preempted is None:
                    self.running.appendleft(seq)
                    can_schedule = False
                    break
                self.preempt(seq_preempted)
                
            if not can_schedule:
                # 无法分配资源且无法抢占，立刻中断本轮剩余请求的调度
                break
                
            num_seqs += 1
            self.block_manager.may_append(seq, extra_tokens=1)
            scheduled_seqs.append(seq)
            
        if not scheduled_seqs:
            return [], False
            
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def _chunked_prefill_schedule(self) -> tuple[list[Sequence], bool]:
        token_budget = self.max_num_batched_tokens

        # prefill
        temp_waiting = deque()
        scheduled_seqs = []
        num_seqs = 0
        while self.waiting and token_budget > 0 and num_seqs < self.max_num_seqs:
            seq = self.waiting.popleft()

            if (not seq.block_table) and (not self.block_manager.can_allocate(seq)):
                temp_waiting.append(seq)
                continue

            if not seq.block_table:
                self.block_manager.allocate(seq)

            prompt_tokens_left = len(seq) - seq.num_processed_tokens
            assert prompt_tokens_left > 0
            if prompt_tokens_left <= token_budget:
                seq.status = SequenceStatus.RUNNING
                scheduled_seqs.append(seq)
                num_seqs += 1
                seq.num_tokens_to_process = prompt_tokens_left
                token_budget -= prompt_tokens_left
                self.running.append(seq)
            else:
                chunk_size = token_budget
                seq.status = SequenceStatus.RUNNING
                scheduled_seqs.append(seq)
                num_seqs += 1
                seq.num_tokens_to_process = chunk_size
                token_budget = 0

        if temp_waiting:
            self.waiting.extendleft(reversed(temp_waiting))

        if scheduled_seqs:
            return scheduled_seqs, True

        # decode
        while self.running and token_budget >= 1 and num_seqs < self.max_num_seqs:
            seq = self.running.popleft()
            
            can_schedule = True
            while not self.block_manager.can_append(seq, extra_tokens=1):
                seq_preempted = self._pop_preempt_candidate()
                if seq_preempted is None:
                    self.running.appendleft(seq)
                    can_schedule = False
                    break
                self.preempt(seq_preempted)
                
            if not can_schedule:
                break
                
            num_seqs += 1
            self.block_manager.may_append(seq, extra_tokens=1)
            scheduled_seqs.append(seq)
            token_budget -= 1
            
        if not scheduled_seqs:
            return [], False
            
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        self.block_manager.deallocate(seq)
        if self.use_async_scheduling:
            seq.clear_placeholder_tokens()
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> list[bool]:
        def reach_end(seq: Sequence):
            return (not seq.ignore_eos and seq.last_token == self.eos) or seq.num_completion_tokens == seq.max_tokens

        for seq, token_id in zip(seqs, token_ids):
            # 过滤异步流水线残留的幽灵 Token
            if seq.is_finished:
                continue
                
            if seq.is_speculative:  # Speculative decoding
                accepted_count = len(seq.pending_accepted_tokens)
                if accepted_count > 0:
                    end_index = -1
                    for i, t in enumerate(seq.pending_accepted_tokens):
                        if (not seq.ignore_eos and t == self.eos) or (seq.num_completion_tokens - self.num_speculative_tokens + i + 1 == seq.max_tokens):
                            end_index = i
                            break
                    if end_index != -1:
                        to_pop = self.num_speculative_tokens - (end_index + 1)
                        if to_pop > 0:
                            seq.pop_last_n_tokens(to_pop)
                        seq.pending_accepted_tokens.clear()
                        seq.status = SequenceStatus.FINISHED
                        self.block_manager.deallocate(seq)
                        if seq in self.running:
                            self.running.remove(seq)
                        continue

                seq.num_processed_tokens += 1 + accepted_count
                if accepted_count < self.num_speculative_tokens:
                    to_pop = self.num_speculative_tokens - accepted_count
                    seq.pop_last_n_tokens(to_pop)
                    seq.draft_num_processed_tokens = seq.num_processed_tokens
                else: 
                    seq.draft_num_processed_tokens = seq.num_processed_tokens - 1
                seq.pending_accepted_tokens.clear()

                if seq.num_placeholder_tokens > 0:
                    seq.replace_placeholder_tokens([token_id])
                else:
                    seq.append_token(token_id)
                self.block_manager.finalize_block_if_full(seq)
                if reach_end(seq):
                    seq.status = SequenceStatus.FINISHED
                    self.block_manager.deallocate(seq)
                    if seq in self.running:
                        self.running.remove(seq)
            elif seq.num_tokens_to_process is not None:  # Prefill
                seq.num_processed_tokens += seq.num_tokens_to_process
                seq.num_tokens_to_process = None 
                if seq.num_processed_tokens >= seq.num_prompt_tokens:
                    seq.status = SequenceStatus.RUNNING
                    if seq in self.waiting:
                        self.waiting.remove(seq)
                    if seq not in self.running:
                        self.running.append(seq)

                if seq.num_placeholder_tokens > 0:
                    seq.replace_placeholder_tokens([token_id])
                else:
                    seq.append_token(token_id)
                self.block_manager.finalize_block_if_full(seq)
                if reach_end(seq):
                    seq.status = SequenceStatus.FINISHED
                    self.block_manager.deallocate(seq)
                    if seq in self.running:
                        self.running.remove(seq)
            else:  # Naive decoding
                if seq.num_placeholder_tokens > 0:
                    seq.replace_placeholder_tokens([token_id])
                else:
                    seq.append_token(token_id)
                self.block_manager.finalize_block_if_full(seq)
                if reach_end(seq):
                    seq.status = SequenceStatus.FINISHED
                    self.block_manager.deallocate(seq)
                    if seq in self.running:
                        self.running.remove(seq)

    def _pop_preempt_candidate(self) -> Sequence | None:
        if not self.running:
            return None
        if not self.use_async_scheduling:
            return self.running.pop()
        skipped: list[Sequence] = []
        candidate: Sequence | None = None
        while self.running:
            seq = self.running.pop()
            if seq.num_placeholder_tokens == 0:
                candidate = seq
                break
            skipped.append(seq)
        for seq in reversed(skipped):
            self.running.append(seq)
        return candidate