import os
import random
import click
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaTokenizer,
    pipeline
)
import torch
import numpy as np

import lm_eval
from lm_eval.models.huggingface import HFLM
import functools
import copy
import json
import time

import logging
logger = logging.getLogger(__name__)

from datasets import load_dataset
from evaluate import load
from tqdm import tqdm
os.environ["HF_ALLOW_CODE_EVAL"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import utils
from helper_svd_llm_qwen3 import Helper


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    

@click.command()
@click.option("-m", "--model", type=click.Path(file_okay=True), help="path to model file", default=None)
def cli(**kwargs):
    args = utils.EasyDict(**kwargs)
    print(args)

    model_path = args.model
    max_memory = "80000MB"
    max_memory = {i: max_memory for i in range(1)}
    
    model = AutoModelForCausalLM.from_pretrained(
            model_path,
            cache_dir=None,
            device_map="auto",
            quantization_config = None,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
    )
    tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            cache_dir=None,
            padding_side="right",
            use_fast=False, # Fast tokenizer giving issues.
        )
    print("Model created")
    
    # print(model)
    
    model.eval()
    setup_seed(42)
    
    # ppl = utils.eval_ppl(model, tokenizer)    # 9.2507
    # print('Original ppl: ', ppl)
    
    helper_params = {'intermediate_size': model.config.intermediate_size, 
                     'hidden_size': model.config.hidden_size}
    helper = Helper(model, torch.bfloat16, **helper_params)
    print("Helper created")
    
    # Calibration data
    # """
    # wiki_train_dataset = utils.get_wikitext2(256, 3, 4096, tokenizer, 'wiki')
    # with open('wiki_256_4096_qwen3.json', 'w') as json_file:
    #     json.dump(wiki_train_dataset, json_file, ensure_ascii=False, indent=4)
    with open('wiki_256_4096_qwen3.json', 'r') as file:
        prompts = json.load(file)
    # """
    
    # Compute XX^T
    # """
    generation_pipeline = pipeline(task="text-generation", model=model, tokenizer=tokenizer)
    print("Pipeline created")
    t_start_time = time.time()
    with helper:
        for text in prompts:    # prompts[:3] 3 samples for fast testing.
            prompt_token_count = len(generation_pipeline.tokenizer.encode(text, return_tensors="pt")[0])
            print('prompt token count: ', prompt_token_count)
            generation_pipeline(text, max_length=int(prompt_token_count), pad_token_id=tokenizer.eos_token_id, truncation=True)
    t_end_time = time.time()
    t_duration = t_end_time - t_start_time
    print(f"Collect training data costs avg: {t_duration/len(prompts): .5f} s, all: {t_duration/60: .2f} min, {t_duration: .5f} s. ")
    print('Collect training data Done')
    # """
    
    # Record XX^T
    """
    for name, module in model.named_modules():
        suffix = name.split(".")[-1]
        if suffix not in ["gate_proj", "up_proj", "down_proj", "q_proj", "k_proj", "v_proj", "o_proj"]:
            continue
        layer_idx = int(name.split(".")[-3])
        raw_scaling_diag_matrix = getattr(module, f'raw_scaling_diag_matrix_{layer_idx}')
        # torch.save(raw_scaling_diag_matrix, os.path.join('xxx/raw_scaling_diag_matrix', f"{name}.raw_scaling_diag_matrix"))
        print(name, 'raw scaling diag matrix saved')
    """
    
    # Rank Allocation
    print('Uniform Rank')
    M = model.config.hidden_size
    N = model.config.intermediate_size
    K = model.config.hidden_size / (model.config.num_attention_heads / model.config.num_key_value_heads)
    layers_num = model.config.num_hidden_layers
    target_rate = 0.8
    mlp_rank = int(M * N * target_rate / (M + N))
    attn_rank = int(M * M * target_rate / (M + M))
    attn_rank_k_v = int(K * M * target_rate / (K + M))
    config = {"gate_proj": mlp_rank, "up_proj": mlp_rank, "down_proj": mlp_rank, 
            "q_proj": attn_rank,  "k_proj": attn_rank_k_v, 
            "v_proj": attn_rank_k_v, "o_proj": attn_rank}
    desired_ranks = {}
    for layer_idx in range(layers_num):
        for suffix in ["gate_proj", "up_proj", "down_proj", "q_proj", "k_proj", "v_proj", "o_proj"]:
            if f'{layer_idx}' not in desired_ranks.keys():
                desired_ranks[f'{layer_idx}'] = {suffix: (config[suffix], None)}
            else:
                desired_ranks[f'{layer_idx}'][suffix] = (config[suffix], None)
    skipped_layers = [] # 0, 1, 34, 35
    for layer_idx in skipped_layers:
        desired_ranks.pop(f'{layer_idx}', None)
    # print(desired_ranks)
    
    
    active_params = model_params = 8030269440
    dump_dest = 'usv_files'
    # """ SVD-LLM
    for filename in os.listdir(dump_dest):
        if filename.split('.')[-1] not in ['wu', 'wv']:
            continue
        file_path = os.path.join(dump_dest, filename)
        if os.path.exists(file_path):
            os.remove(file_path)
            print(f'{file_path} deletion.')
    for name, module in model.named_modules():
        suffix = name.split(".")[-1]
        if suffix not in ["gate_proj", "up_proj", "down_proj", "q_proj", "k_proj", "v_proj", "o_proj"]:
            continue
        layer_idx = int(name.split(".")[-3])
        if f'{layer_idx}' not in desired_ranks:
            continue
        
        # ''' whitening SVD
        raw_scaling_diag_matrix = getattr(module, f'raw_scaling_diag_matrix_{layer_idx}').double().to(model.device)
        # raw_scaling_diag_matrix = torch.load(f'/xxx/{name}.raw_scaling_diag_matrix').double().to(model.device)
        
        try:
            scaling_diag_matrix = torch.linalg.cholesky(raw_scaling_diag_matrix).float().to(model.device)
        except Exception as e:
            print(name, "Warning: eigen scaling_diag_matrix is not positive!")
            if torch.isnan(raw_scaling_diag_matrix).any():
                print("Warning: scaling_diag_matrix contains NaN!")
            elif torch.isinf(raw_scaling_diag_matrix).any():
                print("Warning: scaling_diag_matrix contains Inf!")
            if not torch.equal(raw_scaling_diag_matrix, raw_scaling_diag_matrix.T):
                print("Warning: scaling_diag_matrix is not a symmetric matrix!")
            eigenvalues = torch.linalg.eigvalsh(raw_scaling_diag_matrix)
            raw_scaling_diag_matrix += (- eigenvalues[0] + 1e-3) * torch.eye(raw_scaling_diag_matrix.shape[0]).to(model.device)
            scaling_diag_matrix = torch.linalg.cholesky(raw_scaling_diag_matrix).float().to(model.device)
        
        try:
            scaling_matrix_inv = torch.linalg.inv(scaling_diag_matrix)
        except Exception as e:
            print(name, "Warning: scaling_diag_matrix is not full rank!")
            scaling_diag_matrix += 1e-3 * torch.eye(scaling_diag_matrix.shape[0]).to(model.device)
            scaling_matrix_inv = torch.linalg.inv(scaling_diag_matrix).to(model.device)
        
        W = module.weight.float()
        
        if W.device != scaling_diag_matrix.device:
            scaling_diag_matrix = scaling_diag_matrix.to(W.device)
        W_scale = torch.matmul(W, scaling_diag_matrix)
        if layer_idx == 0:
            print('W scale shape: ', suffix, W_scale.shape)
        
        u, s, v = torch.linalg.svd(W_scale, full_matrices=False)    # The singular values are returned in descending order.
        if layer_idx == 0:
            print('分解后 decomposition: ', name, u.shape, s.shape, v.shape, W.shape, scaling_matrix_inv.shape)
        
        torch.save(u, os.path.join(dump_dest, f"{name}.u"))
        # torch.save(v, os.path.join(dump_dest, f"{name}.v"))
        torch.save(s, os.path.join(dump_dest, f"{name}.s"))
        print(name, 'u s v saved.', dump_dest)
        
        if v.device != scaling_matrix_inv.device:
            v = v.to(scaling_matrix_inv.device)
        v_inv = v @ scaling_matrix_inv
        torch.save(v_inv, os.path.join(dump_dest, f"{name}.v_inv"))
        print(name, 'v_inv saved.', dump_dest)
        # '''
        
        v = v_inv
        # u = torch.load(os.path.join(dump_dest, f"{name}.u"), map_location=torch.device('cuda'))
        # s = torch.load(os.path.join(dump_dest, f"{name}.s"), map_location=torch.device('cuda'))
        # v = torch.load(os.path.join(dump_dest, f"{name}.v_inv"), map_location=torch.device('cuda'))
        k = desired_ranks[f'{layer_idx}'][suffix][0]
        if k == 0:
            print(f"{name} skipped due to near full rank. \n")
            continue
        u, v = utils.get_uv(u, s, v, k)
        torch.save(u, os.path.join(dump_dest, f"{name}.wu"))
        torch.save(v, os.path.join(dump_dest, f"{name}.wv"))
        print(f"{name} {k} tok/last-k wu wv saved.")
        active_params -= module.weight.numel() - v.numel() - u.numel()
    print(f"Compression rate: {1 - active_params/model_params:.4f}")
    # """
    
    pruned_layer_idx_list = [i for i in range(model.config.num_hidden_layers)]    # 2, 34
    helper.apply_sola_to_model(dump_dest, pruned_layer_idx_list, desired_ranks, model, False)
    utils.clear_torch_cache()
    print(f'Appling Done')
    
    model.eval()
    setup_seed(42)
    
    # torch.save(model.state_dict(), f'{model_path.split("/")[-1]}_{target_rate}.pth')
    # print(f'Model saved')
    
    ppl = utils.eval_ppl(model, tokenizer)
    print('Decomposed ppl: ', ppl)
    
    ''' # Evaluate lm eval accuracy
    hflm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=8)
    task_names = ['piqa', 'hellaswag', 'boolq', 'winogrande', 'arc_easy', 'arc_challenge', 'openbookqa']
    results = lm_eval.simple_evaluate(hflm, tasks=task_names, num_fewshot=0, batch_size=8)[
        'results'
    ]
    print(results)
    metric_vals = {task: round(result.get(utils.TASK_METRIC_MAP[task]), 4) for task, result in results.items()}
    acc_avg = utils.calculate_avg_accuracy(task_names, results)
    metric_vals['average'] = round(acc_avg, 4)
    print(metric_vals)
    
    utils.eval_mmlu(model, tokenizer, 5, "data/mmlu-data")
    print('Eval MMLU Done \n')
    '''
    

if __name__ == "__main__":
    cli()
