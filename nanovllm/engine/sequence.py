from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    block_size = 256
    counter = count()

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        self.seq_id = next(Sequence.counter)
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)
        self.num_cached_tokens = 0
        self.num_processed_tokens = 0
        self.num_tokens_to_process = None
        self.num_placeholder_tokens = 0
        self.block_table = []
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

        # Speculative decoding fields
        self.is_speculative = False
        self.pending_accepted_tokens = []

        self.is_draft = False
        self.draft_block_table = []
        self.draft_num_processed_tokens = 0
        self.draft_num_tokens_to_process = 0

        # Speculative decoding metrics, sequence level
        self.num_speculative_proposed_total = 0
        self.num_speculative_accepted_total = 0

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def num_cached_blocks(self):
        return self.num_cached_tokens // self.block_size

    @property
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    @property
    def num_tokens_effective(self):
        return self.num_tokens + self.num_placeholder_tokens

    @property
    def num_blocks_effective(self):
        return (self.num_tokens_effective + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens_effective(self):
        return self.num_tokens_effective - (self.num_blocks_effective - 1) * self.block_size

    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def append_placeholder_tokens(self, n: int = 1):
        if n <= 0:
            return
        self.num_placeholder_tokens += n

    def clear_placeholder_tokens(self):
        self.num_placeholder_tokens = 0

    def replace_placeholder_tokens(self, new_token_ids: list[int]):
        if not new_token_ids:
            return
        if self.num_placeholder_tokens >= len(new_token_ids):
            self.num_placeholder_tokens -= len(new_token_ids)
        else:
            self.num_placeholder_tokens = 0
            
        self.token_ids.extend(new_token_ids)
        self.last_token = new_token_ids[-1]
        self.num_tokens += len(new_token_ids)

    def pop_last_n_tokens(self, n: int):
        if n <= 0:
            return
        if n >= self.num_tokens - 1:
            n = self.num_tokens - 1
        del self.token_ids[-n:]
        self.num_tokens -= n
        self.last_token = self.token_ids[-1]

    def __getstate__(self):
        return (
            self.num_tokens,
            self.num_prompt_tokens,
            self.num_cached_tokens,
            self.block_table,
            self.num_processed_tokens,
            self.num_tokens_to_process,
            self.num_placeholder_tokens,
            self.token_ids if self.num_completion_tokens == 0 else self.last_token,
        )

    def __setstate__(self, state):
        (
            self.num_tokens,
            self.num_prompt_tokens,
            self.num_cached_tokens,
            self.block_table,
            self.num_processed_tokens,
            self.num_tokens_to_process,
            self.num_placeholder_tokens,
        ) = state[:-1]
        if self.num_completion_tokens == 0:
            self.token_ids = state[-1]
            self.last_token = self.token_ids[-1] if self.token_ids else -1
        else:
            self.last_token = state[-1]