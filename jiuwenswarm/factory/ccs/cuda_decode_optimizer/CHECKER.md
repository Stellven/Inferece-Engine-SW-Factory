# CUDA Decode Optimizer Checker (DGX Spark SM121)

Require an intact patch at the pinned `llama.cpp` (`9048bad8d`) parent, strictly within the 24 verified CUDA decode / graph / context files in `SOURCE_PATHS` (rejecting any test, benchmark, scoring, or legacy Bluezone files). Verify the cached opt-in gate (`LLAMA_CUDA_DECODE_OPT=1`) and native INFO activation marker (`cuda_decode_optimizer: active`) in added source, with no artificial line-count cap.

The source-stage checker establishes static eligibility only. Final acceptance requires clean `sm_121` compilation, paired single-GPU GB10 throughput measurement, and passing `lab_quality` lossless verification (≥368 paired GSM8K accuracy cases + held-out perplexity ratio).
