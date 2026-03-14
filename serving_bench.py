import os
import time
import numpy as np
from random import randint, seed
from tqdm.auto import tqdm
from nanovllm import LLM, SamplingParams

# --- Seed for reproducibility ---
seed(100)
np.random.seed(100)

class RequestMetrics:
    """Stores metrics for a single request."""
    def __init__(self, request_id, input_len):
        self.request_id = request_id
        self.input_len = input_len
        self.submission_time = -1
        self.first_token_time = -1
        self.completion_time = -1
        self.output_len = -1

    def record_first_token(self):
        if self.first_token_time == -1:
            self.first_token_time = time.perf_counter()

    def record_completion(self, output_ids):
        self.completion_time = time.perf_counter()
        self.output_len = len(output_ids)

    @property
    def ttft(self):
        return self.first_token_time - self.submission_time

    @property
    def tpot(self):
        if self.output_len > 1:
            return (self.completion_time - self.first_token_time) / (self.output_len - 1)
        return float('nan')

    @property
    def latency(self):
        return self.completion_time - self.submission_time
    

def warm_up(engine, random_input_len):
    """Warm up the engine to capture CUDA graphs and allocate memory."""
    print("--- Warming up the engine ---")
    prompts = [[randint(0, 10000) for _ in range(random_input_len)] for _ in range(10)]
    sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=10) for _ in range(10)]
    _ = engine.generate(prompts, sampling_params, use_tqdm=False)
    print("--- Warm up completed ---\n")
    

def main():
    # ==========================================
    # 核心测试参数配置区 (Hardcoded Configurations)
    # ==========================================
    model_path = "/home/bxdu/qwen3-8b"
    
    # 负载配置
    num_requests = 256            # 测试总请求数
    request_rate = 8.0             # 每秒到达的请求数 (泊松分布)
    random_input_len = 128        # 模拟长文本输入长度
    random_output_len = 128        # 模拟输出长度
    
    # 引擎调度与显存配置
    max_model_len = 4096
    max_num_batched_tokens = 2048  # Chunked Prefill 模式下，单次 Batch 的 Token 预算池
    max_num_seqs = 2048             # 最大并发序列数
    chunked_prefill = True         # 开启混合批处理 (V1 调度)
    
    # 硬件与执行配置
    tensor_parallel_size = 1
    enforce_eager = False
    # ==========================================

    print(f"\n--- Running benchmark with num-requests: {num_requests}, request-rate: {request_rate} req/s ---")
    print(f"--- Chunked Prefill: {chunked_prefill}, Max Batched Tokens: {max_num_batched_tokens} ---")
    
    llm = LLM(
        model=model_path, 
        enforce_eager=enforce_eager, 
        max_model_len=max_model_len, 
        speculative_model=None,
        max_num_batched_tokens=max_num_batched_tokens, 
        max_num_seqs=max_num_seqs, 
        tensor_parallel_size=tensor_parallel_size,
        chunked_prefill=chunked_prefill,
    )
    engine = llm
    
    warm_up(engine, random_input_len)

    # --- Generate random prompts ---
    prompts = [[randint(0, 10000) for _ in range(random_input_len)] for _ in range(num_requests)]
    sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=random_output_len) for _ in range(num_requests)]

    # --- Generate request arrival times ---
    request_intervals = np.random.exponential(1.0 / request_rate, num_requests)
    arrival_times = np.cumsum(request_intervals)

    # --- Benchmark loop ---
    metrics = {}
    requests_sent = 0
    start_time = time.perf_counter()
    completed_latencies = []

    with tqdm(total=num_requests, desc="Processing Requests") as pbar:
        while requests_sent < num_requests or not engine.is_finished():
            current_time = time.perf_counter()
            
            # --- Send new requests at their scheduled arrival times ---
            while requests_sent < num_requests and current_time - start_time >= arrival_times[requests_sent]:
                prompt = prompts[requests_sent]
                sp = sampling_params[requests_sent]
                
                engine.add_request(prompt, sp)
                
                new_seq = engine.scheduler.waiting[-1]
                seq_id = new_seq.seq_id
                req_metrics = RequestMetrics(seq_id, len(prompt))
                req_metrics.submission_time = start_time + arrival_times[requests_sent]
                metrics[seq_id] = req_metrics
                
                requests_sent += 1

            # --- Engine step ---
            if not engine.is_finished():
                finished_outputs, _ = engine.step()

                # 稳健记录 TTFT：只要 token 数量大于 prompt 数量，就说明至少生成了 1 个新 token
                for seq in engine.scheduler.running:
                    if seq.seq_id in metrics and len(seq) > seq.num_prompt_tokens:
                        metrics[seq.seq_id].record_first_token()

                # for seq_id, output_ids in finished_outputs:
                #     if seq_id in metrics:
                #         # 兜底：如果直接 finished，确保 first_token_time 被记录
                #         metrics[seq_id].record_first_token() 
                #         metrics[seq_id].record_completion(output_ids)
                        
                #         completed_latencies.append(metrics[seq_id].latency)
                #         avg_latency = np.mean(completed_latencies)
                #         pbar.set_postfix({"Avg Latency": f"{avg_latency:.2f}s"})
                #         pbar.update(1)
                for output in finished_outputs:
                    # 兼容不同版本 engine.step() 的返回格式
                    if isinstance(output, tuple):
                        seq_id = output[0]
                        output_ids = output[1]
                    else:
                        # 当前返回的是 Sequence 对象
                        seq_id = output.seq_id
                        output_ids = getattr(output, 'completion_token_ids', [])

                    if seq_id in metrics:
                        # 兜底：如果直接 finished，确保 first_token_time 被记录
                        metrics[seq_id].record_first_token() 
                        metrics[seq_id].record_completion(output_ids)
                        
                        completed_latencies.append(metrics[seq_id].latency)
                        avg_latency = np.mean(completed_latencies)
                        pbar.set_postfix({"Avg Latency": f"{avg_latency:.2f}s"})
                        pbar.update(1)
            else:
                # 避免 CPU 空转
                time.sleep(0.005)

    end_time = time.perf_counter()
    total_time = end_time - start_time

    # --- Calculate and print metrics ---
    total_input_tokens = sum(m.input_len for m in metrics.values())
    total_output_tokens = sum(m.output_len for m in metrics.values() if m.output_len != -1)
    
    avg_ttft = np.mean([m.ttft for m in metrics.values() if m.first_token_time != -1])
    avg_tpot = np.mean([m.tpot for m in metrics.values() if not np.isnan(m.tpot)])
    avg_latency = np.mean([m.latency for m in metrics.values() if m.completion_time != -1])
    throughput = (total_input_tokens + total_output_tokens) / total_time

    print("\n" + "="*40)
    print(" Benchmark Results ".center(40, "="))
    print("="*40)
    print(f"Total time:       {total_time:.2f} s")
    print(f"Requests sent:    {requests_sent}")
    print(f"Total tokens:     {total_input_tokens + total_output_tokens}")
    print("-" * 40)
    print(f"Throughput:       {throughput:.2f} tokens/s")
    print(f"Average TTFT:     {avg_ttft * 1000:.2f} ms")
    print(f"Average TPOT:     {avg_tpot * 1000:.2f} ms")
    print(f"Average Latency:  {avg_latency:.2f} s")
    print("="*40 + "\n")

if __name__ == "__main__":
    main()