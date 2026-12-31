# Implement a Guarded CUDA Decode Optimization (DGX Spark SM121)

Follow `METHOD.md` and `SOURCE-MAP.md` in the owned `llama.cpp` (`9048bad8d`) checkout. Target single-GPU NVIDIA GB10 (`sm_121`, 121 GiB unified memory, 273 GB/s bandwidth): reduce decode kernel launch overhead, fuse adjacent lightweight ops to avoid unified-memory round-trips, and preserve/extend CUDA graph capture or decode buffer reuse. Gate changes behind `LLAMA_CUDA_DECODE_OPT=1`, never edit test/eval/quality-gate paths, and verify compilation (`sm_121`) plus lossless `lab_quality` (368 GSM8K + PPL) compliance.
