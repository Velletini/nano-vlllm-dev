import atexit
from dataclasses import dataclass, fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp
import torch

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


@dataclass
class _AsyncPending:
    seqs: list[Sequence]
    is_prefill: bool
    seq_ids: list[int]
    gpu_output_ids: torch.Tensor
    cpu_output_ids: torch.Tensor
    event: torch.cuda.Event


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        self.use_async_scheduling = config.use_async_scheduling
        self._pending: _AsyncPending | None = None
        self._d2h_stream: torch.cuda.Stream | None = None
        if self.use_async_scheduling:
            self._d2h_stream = torch.cuda.Stream()
        atexit.register(self.exit)

    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def step(self):
        if not self.use_async_scheduling:
            return self._step_sync()
        return self._step_async()

    def _step_sync(self):
        seqs, is_prefill = self.scheduler.schedule()
        if not seqs:
            return [], 0
            
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
            
        # 记录本次处理前还未结束的序列
        active_seqs = [seq for seq in seqs if not seq.is_finished]
        self.scheduler.postprocess(seqs, token_ids)
        
        outputs = []
        for seq in active_seqs:
            if seq.is_finished: # 只有本轮刚刚触发 FINISHED 的才对外输出
                proposed = getattr(seq, "num_speculative_proposed_total", 0)
                accepted = getattr(seq, "num_speculative_accepted_total", 0)
                outputs.append((seq.seq_id, seq.completion_token_ids, proposed, accepted))
        num_tokens = sum(len(seq) for seq in seqs) if is_prefill else -len(seqs)
        return outputs, num_tokens

    def _step_async(self):
        outputs = []
        seqs, is_prefill = self.scheduler.schedule()

        if not seqs:
            if self._pending is not None:
                outputs = self._finalize_pending()
            return outputs, 0

        token_ids = self.model_runner.call("run", seqs, is_prefill)
        assert isinstance(token_ids, torch.Tensor), "Async scheduling expects GPU tensor output."

        pending = self._start_async_copy(seqs, is_prefill, token_ids)

        for seq in seqs:
            seq.append_placeholder_tokens(1)

        if self._pending is not None:
            outputs = self._finalize_pending()

        self._pending = pending

        num_tokens = sum(len(seq) for seq in seqs) if is_prefill else -len(seqs)
        return outputs, num_tokens

    def _start_async_copy(self, seqs: list[Sequence], is_prefill: bool, gpu_output_ids: torch.Tensor) -> _AsyncPending:
        assert self._d2h_stream is not None
        cpu_output_ids = torch.empty_like(gpu_output_ids, device="cpu", pin_memory=True)
        self._d2h_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self._d2h_stream):
            cpu_output_ids.copy_(gpu_output_ids, non_blocking=True)
            event = torch.cuda.Event()
            event.record(self._d2h_stream)
        seq_ids = [seq.seq_id for seq in seqs]
        return _AsyncPending(
            seqs=seqs,
            is_prefill=is_prefill,
            seq_ids=seq_ids,
            gpu_output_ids=gpu_output_ids,
            cpu_output_ids=cpu_output_ids,
            event=event,
        )

    def _finalize_pending(self) -> list[tuple[int, list[int], int, int]]:
        assert self._pending is not None
        pending = self._pending
        pending.event.synchronize()
        token_ids = pending.cpu_output_ids.tolist()
        
        # 记录本次处理前还未结束的序列
        active_seqs = [seq for seq in pending.seqs if not seq.is_finished]
        self.scheduler.postprocess(pending.seqs, token_ids)
        
        outputs = []
        for seq in active_seqs:
            if seq.is_finished: # 只有本轮刚刚触发 FINISHED 的才对外输出
                proposed = getattr(seq, "num_speculative_proposed_total", 0)
                accepted = getattr(seq, "num_speculative_accepted_total", 0)
                outputs.append((seq.seq_id, seq.completion_token_ids, proposed, accepted))
        self._pending = None
        return outputs

    def is_finished(self):
        return self.scheduler.is_finished() and self._pending is None

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        if use_tqdm:
            pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if use_tqdm:
                if num_tokens > 0:
                    prefill_throughput = num_tokens / (perf_counter() - t)
                else:
                    decode_throughput = -num_tokens / (perf_counter() - t)
                pbar.set_postfix({
                    "Prefill": f"{int(prefill_throughput)}tok/s",
                    "Decode": f"{int(decode_throughput)}tok/s",
                })
            for item in output:
                seq_id, token_ids, proposed, accepted = item
                outputs[seq_id] = {"token_ids": token_ids, "proposed": proposed, "accepted": accepted}
                if use_tqdm:
                    pbar.update(1)
        ordered = [outputs[seq_id] for seq_id in sorted(outputs)]
        outputs = [{
            "text": self.tokenizer.decode(item["token_ids"], skip_special_tokens=True),
            "token_ids": item["token_ids"],
            "proposed": item["proposed"],
            "accepted": item["accepted"],
        } for item in ordered]
        if use_tqdm:
            pbar.close()
        return outputs