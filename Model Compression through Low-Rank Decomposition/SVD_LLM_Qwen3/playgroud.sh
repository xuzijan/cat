#!/bin/bash

CUDA_VISIBLE_DEVICES="6" python playground_svd_llm_qwen3.py --model="/ssd/shared/Qwen3-8B" --mode="svdllm" --target_rate=0.8 --calib_num=3