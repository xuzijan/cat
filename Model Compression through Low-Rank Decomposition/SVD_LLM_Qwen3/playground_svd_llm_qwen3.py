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
@click.option("--mode", type=click.Choice(["naive", "svdllm", "cat-only", "skip-only", "skipcat"]), default="svdllm", show_default=True)
@click.option("--target_rate", type=float, default=0.8, show_default=True, help="target_rate used in rank allocation")
@click.option("--intermediate_root", type=click.Path(file_okay=False, dir_okay=True, writable=True), default="/data/xuzijian/skipcat_intermediate", show_default=True)
@click.option("--result_root", type=click.Path(file_okay=False, dir_okay=True, writable=True), default="/home/xuzijian/cat", show_default=True)
@click.option("--calib_prompts_json", type=click.Path(file_okay=True), default=None, help="path to wiki prompts json")
@click.option("--calib_num", type=int, default=0, show_default=True, help="0 means use all prompts; otherwise use first N prompts")
@click.option("--seed", type=int, default=42, show_default=True)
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
    setup_seed(args.seed)
    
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
    # calibration prompts
    if args.calib_prompts_json is None:
        args.calib_prompts_json = os.path.join(os.path.dirname(__file__), "wiki_256_4096_qwen3.json")
    with open(args.calib_prompts_json, "r") as file:
        prompts = json.load(file)
    if args.calib_num and args.calib_num > 0:
        prompts = prompts[: args.calib_num]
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
    target_rate = float(args.target_rate)

    # Baseline (naive SVD-LLM) ranks
    mlp_rank_base = int(M * N * target_rate / (M + N))
    attn_rank_q_base = int(M * M * target_rate / (M + M))
    attn_rank_k_v_base = int(K * M * target_rate / (K + M))

    # Cat-only: share projection within (q,k,v) and (gate,up) groups.
    # Note: we keep down_proj and o_proj as in naive baseline.
    cat_enabled = args.mode in ["cat-only", "skipcat"]
    if cat_enabled:
        # For attention: naive attn budget = 2*M*rq + 2*(M+K)*rk
        # Cat attn budget  = 2*(M+K)*rcat  => rcat = (M*rq + (M+K)*rk)/(M+K)
        denom_attn = (M + K)
        attn_rank_shared = 0 if denom_attn == 0 else int((M * attn_rank_q_base + denom_attn * attn_rank_k_v_base) / denom_attn)

        # For MLP: naive mlp budget = 2*(M+N)*r
        # Cat mlp budget = (M+2N)*rcat  => rcat = 2*(M+N)*r/(M+2N)
        denom_mlp = (M + 2 * N)
        mlp_rank_shared = 0 if denom_mlp == 0 else int(2 * (M + N) * mlp_rank_base / denom_mlp)

        config = {
            "gate_proj": mlp_rank_shared,
            "up_proj": mlp_rank_shared,
            "down_proj": mlp_rank_base,
            "q_proj": attn_rank_shared,
            "k_proj": attn_rank_shared,
            "v_proj": attn_rank_shared,
            "o_proj": attn_rank_q_base,
        }
        print(f"[Cat enabled] attn_rank_shared={attn_rank_shared}, mlp_rank_shared={mlp_rank_shared}")
    else:
        config = {
            "gate_proj": mlp_rank_base,
            "up_proj": mlp_rank_base,
            "down_proj": mlp_rank_base,
            "q_proj": attn_rank_q_base,
            "k_proj": attn_rank_k_v_base,
            "v_proj": attn_rank_k_v_base,
            "o_proj": attn_rank_q_base,
        }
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
    intermediate_root = args.intermediate_root
    dump_dest = os.path.join(intermediate_root, f"usv_files_{args.mode}_tr{target_rate:.3f}")
    os.makedirs(dump_dest, exist_ok=True)
    # """ SVD-LLM
    for filename in os.listdir(dump_dest):
        if filename.split('.')[-1] not in ['wu', 'wv', 'skip_perm', 'skip_invA1', 'skip_BA1']:
            continue
        file_path = os.path.join(dump_dest, filename)
        if os.path.exists(file_path):
            os.remove(file_path)
            print(f'{file_path} deletion.')

    # Cat-only shared projection decomposition (Cat: share projection within layer)
    cat_enabled = args.mode in ["cat-only", "skipcat"]
    module_by_name = dict(model.named_modules()) if cat_enabled else None
    cat_attn_processed_layers = set()
    cat_mlp_processed_layers = set()

    for name, module in model.named_modules():
        suffix = name.split(".")[-1]
        if suffix not in ["gate_proj", "up_proj", "down_proj", "q_proj", "k_proj", "v_proj", "o_proj"]:
            continue
        layer_idx = int(name.split(".")[-3])
        if f'{layer_idx}' not in desired_ranks:
            continue

        # -------- Cat-only group decomposition: (q,k,v) and (gate,up) --------
        if cat_enabled:
            layer_key = f"{layer_idx}"

            # Attention Cat group: order-independent for (q,k,v).
            if suffix in ["q_proj", "k_proj", "v_proj"] and layer_idx in cat_attn_processed_layers:
                continue
            if suffix in ["q_proj", "k_proj", "v_proj"] and layer_idx not in cat_attn_processed_layers:
                k_shared = desired_ranks[layer_key]["q_proj"][0]
                if k_shared > 0:
                    base = name.rsplit(".", 1)[0]
                    q_name = base + ".q_proj"
                    k_name = base + ".k_proj"
                    v_name = base + ".v_proj"
                    q_module = module_by_name[q_name]
                    k_module = module_by_name[k_name]
                    v_module = module_by_name[v_name]

                    raw_scaling_diag_matrix = getattr(q_module, f'raw_scaling_diag_matrix_{layer_idx}').double().to(model.device)
                    try:
                        scaling_diag_matrix = torch.linalg.cholesky(raw_scaling_diag_matrix).float().to(model.device)
                    except Exception as e:
                        print(name, "Warning: eigen scaling_diag_matrix is not positive!")
                        if torch.isnan(raw_scaling_diag_matrix).any():
                            print("Warning: scaling_diag_matrix contains NaN!")
                        elif torch.isinf(raw_scaling_diag_matrix).any():
                            print("Warning: scaling_diag_matrix contains Inf!")
                        if not torch.equal(raw_scaling_diag_matrix, raw_scaling_diag_matrix.T):
                            print("Warning: scaling_diag_matrix is not symmetric matrix!")
                        eigenvalues = torch.linalg.eigvalsh(raw_scaling_diag_matrix)
                        raw_scaling_diag_matrix += (- eigenvalues[0] + 1e-3) * torch.eye(raw_scaling_diag_matrix.shape[0]).to(model.device)
                        scaling_diag_matrix = torch.linalg.cholesky(raw_scaling_diag_matrix).float().to(model.device)

                    try:
                        scaling_matrix_inv = torch.linalg.inv(scaling_diag_matrix)
                    except Exception as e:
                        print(name, "Warning: scaling_diag_matrix is not full rank!")
                        scaling_diag_matrix += 1e-3 * torch.eye(scaling_diag_matrix.shape[0]).to(model.device)
                        scaling_matrix_inv = torch.linalg.inv(scaling_diag_matrix).to(model.device)

                    W_q = q_module.weight.float()
                    W_k = k_module.weight.float()
                    W_v = v_module.weight.float()
                    Wcat = torch.cat([W_q, W_k, W_v], dim=0)
                    W_scale = torch.matmul(Wcat, scaling_diag_matrix)

                    u, s, vh = torch.linalg.svd(W_scale, full_matrices=False)
                    if vh.device != scaling_matrix_inv.device:
                        vh = vh.to(scaling_matrix_inv.device)
                    v_inv = vh @ scaling_matrix_inv

                    u_cat, v_shared = utils.get_uv(u, s, v_inv, k_shared)

                    out_q = W_q.shape[0]
                    out_k = W_k.shape[0]
                    out_v = W_v.shape[0]

                    u_q = u_cat[:, :out_q]
                    u_k = u_cat[:, out_q:out_q + out_k]
                    u_v = u_cat[:, out_q + out_k:out_q + out_k + out_v]

                    # SkipCat: if requested, compute Skip buffers on top of the shared Cat projection.
                    if args.mode == "skipcat":
                        with torch.no_grad():
                            # A: (k_shared, din), B: (dout, k_shared)
                            A = v_shared.t().contiguous()
                            col_norm = torch.norm(A.float(), dim=0)
                            perm = torch.argsort(col_norm, descending=True).to(torch.int64)

                            perm_k = perm[:k_shared]
                            A1 = A.index_select(1, perm_k)  # (k_shared x k_shared)
                            eps = 1e-3
                            I = torch.eye(k_shared, device=A1.device, dtype=A1.dtype)
                            try:
                                invA1 = torch.linalg.inv(A1 + eps * I)
                            except Exception:
                                invA1 = torch.linalg.pinv(A1 + eps * I)

                            Bq = u_q.t().contiguous()
                            Bk = u_k.t().contiguous()
                            Bv = u_v.t().contiguous()

                            BA1_q = Bq @ A1  # (out_q x k_shared)
                            BA1_k = Bk @ A1  # (out_k x k_shared)
                            BA1_v = Bv @ A1  # (out_v x k_shared)

                        torch.save(perm.cpu(), os.path.join(dump_dest, f"{q_name}.skip_perm"))
                        torch.save(invA1.to(torch.bfloat16).cpu(), os.path.join(dump_dest, f"{q_name}.skip_invA1"))
                        torch.save(BA1_q.to(torch.bfloat16).cpu(), os.path.join(dump_dest, f"{q_name}.skip_BA1"))

                        torch.save(perm.cpu(), os.path.join(dump_dest, f"{k_name}.skip_perm"))
                        torch.save(invA1.to(torch.bfloat16).cpu(), os.path.join(dump_dest, f"{k_name}.skip_invA1"))
                        torch.save(BA1_k.to(torch.bfloat16).cpu(), os.path.join(dump_dest, f"{k_name}.skip_BA1"))

                        torch.save(perm.cpu(), os.path.join(dump_dest, f"{v_name}.skip_perm"))
                        torch.save(invA1.to(torch.bfloat16).cpu(), os.path.join(dump_dest, f"{v_name}.skip_invA1"))
                        torch.save(BA1_v.to(torch.bfloat16).cpu(), os.path.join(dump_dest, f"{v_name}.skip_BA1"))

                    # Save q/k/v factors (hook expects per-matrix *.wu and *.wv).
                    torch.save(u_q, os.path.join(dump_dest, f"{q_name}.wu"))
                    torch.save(v_shared, os.path.join(dump_dest, f"{q_name}.wv"))
                    torch.save(u_k, os.path.join(dump_dest, f"{k_name}.wu"))
                    torch.save(v_shared, os.path.join(dump_dest, f"{k_name}.wv"))
                    torch.save(u_v, os.path.join(dump_dest, f"{v_name}.wu"))
                    torch.save(v_shared, os.path.join(dump_dest, f"{v_name}.wv"))

                    # Active parameter accounting (for fair compression rate).
                    active_params -= q_module.weight.numel() - v_shared.numel() - u_q.numel()
                    active_params -= k_module.weight.numel() - v_shared.numel() - u_k.numel()
                    active_params -= v_module.weight.numel() - v_shared.numel() - u_v.numel()

                    cat_attn_processed_layers.add(layer_idx)
                    continue

            # MLP Cat group: order-independent for (gate,up).
            if suffix in ["gate_proj", "up_proj"] and layer_idx in cat_mlp_processed_layers:
                continue
            if suffix in ["gate_proj", "up_proj"] and layer_idx not in cat_mlp_processed_layers:
                k_shared = desired_ranks[layer_key]["gate_proj"][0]
                if k_shared > 0:
                    base = name.rsplit(".", 1)[0]
                    gate_name = base + ".gate_proj"
                    up_name = base + ".up_proj"
                    gate_module = module_by_name[gate_name]
                    up_module = module_by_name[up_name]

                    raw_scaling_diag_matrix = getattr(gate_module, f'raw_scaling_diag_matrix_{layer_idx}').double().to(model.device)
                    try:
                        scaling_diag_matrix = torch.linalg.cholesky(raw_scaling_diag_matrix).float().to(model.device)
                    except Exception as e:
                        print(name, "Warning: eigen scaling_diag_matrix is not positive!")
                        if torch.isnan(raw_scaling_diag_matrix).any():
                            print("Warning: scaling_diag_matrix contains NaN!")
                        elif torch.isinf(raw_scaling_diag_matrix).any():
                            print("Warning: scaling_diag_matrix contains Inf!")
                        if not torch.equal(raw_scaling_diag_matrix, raw_scaling_diag_matrix.T):
                            print("Warning: scaling_diag_matrix is not symmetric matrix!")
                        eigenvalues = torch.linalg.eigvalsh(raw_scaling_diag_matrix)
                        raw_scaling_diag_matrix += (- eigenvalues[0] + 1e-3) * torch.eye(raw_scaling_diag_matrix.shape[0]).to(model.device)
                        scaling_diag_matrix = torch.linalg.cholesky(raw_scaling_diag_matrix).float().to(model.device)

                    try:
                        scaling_matrix_inv = torch.linalg.inv(scaling_diag_matrix)
                    except Exception as e:
                        print(name, "Warning: scaling_diag_matrix is not full rank!")
                        scaling_diag_matrix += 1e-3 * torch.eye(scaling_diag_matrix.shape[0]).to(model.device)
                        scaling_matrix_inv = torch.linalg.inv(scaling_diag_matrix).to(model.device)

                    W_g = gate_module.weight.float()
                    W_u = up_module.weight.float()
                    Wcat = torch.cat([W_g, W_u], dim=0)
                    W_scale = torch.matmul(Wcat, scaling_diag_matrix)

                    u, s, vh = torch.linalg.svd(W_scale, full_matrices=False)
                    if vh.device != scaling_matrix_inv.device:
                        vh = vh.to(scaling_matrix_inv.device)
                    v_inv = vh @ scaling_matrix_inv

                    u_cat, v_shared = utils.get_uv(u, s, v_inv, k_shared)

                    out_g = W_g.shape[0]
                    out_u = W_u.shape[0]

                    u_g = u_cat[:, :out_g]
                    u_u = u_cat[:, out_g:out_g + out_u]

                    # SkipCat: compute Skip buffers on top of the shared Cat projection.
                    if args.mode == "skipcat":
                        with torch.no_grad():
                            A = v_shared.t().contiguous()  # (k_shared, din)
                            col_norm = torch.norm(A.float(), dim=0)
                            perm = torch.argsort(col_norm, descending=True).to(torch.int64)

                            perm_k = perm[:k_shared]
                            A1 = A.index_select(1, perm_k)  # (k_shared x k_shared)
                            eps = 1e-3
                            I = torch.eye(k_shared, device=A1.device, dtype=A1.dtype)
                            try:
                                invA1 = torch.linalg.inv(A1 + eps * I)
                            except Exception:
                                invA1 = torch.linalg.pinv(A1 + eps * I)

                            B_gate = u_g.t().contiguous()  # (out_g x k_shared)
                            B_up = u_u.t().contiguous()  # (out_u x k_shared)
                            BA1_gate = B_gate @ A1  # (out_g x k_shared)
                            BA1_up = B_up @ A1  # (out_u x k_shared)

                        torch.save(perm.cpu(), os.path.join(dump_dest, f"{gate_name}.skip_perm"))
                        torch.save(invA1.to(torch.bfloat16).cpu(), os.path.join(dump_dest, f"{gate_name}.skip_invA1"))
                        torch.save(BA1_gate.to(torch.bfloat16).cpu(), os.path.join(dump_dest, f"{gate_name}.skip_BA1"))

                        torch.save(perm.cpu(), os.path.join(dump_dest, f"{up_name}.skip_perm"))
                        torch.save(invA1.to(torch.bfloat16).cpu(), os.path.join(dump_dest, f"{up_name}.skip_invA1"))
                        torch.save(BA1_up.to(torch.bfloat16).cpu(), os.path.join(dump_dest, f"{up_name}.skip_BA1"))

                    torch.save(u_g, os.path.join(dump_dest, f"{gate_name}.wu"))
                    torch.save(v_shared, os.path.join(dump_dest, f"{gate_name}.wv"))
                    torch.save(u_u, os.path.join(dump_dest, f"{up_name}.wu"))
                    torch.save(v_shared, os.path.join(dump_dest, f"{up_name}.wv"))

                    active_params -= gate_module.weight.numel() - v_shared.numel() - u_g.numel()
                    active_params -= up_module.weight.numel() - v_shared.numel() - u_u.numel()

                    cat_mlp_processed_layers.add(layer_idx)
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

        # Skip-only: compute additional buffers for SkipCat-style stable Schur-complement form.
        # We select a column permutation for the projection matrix A (shape k x din) to make A1 (k x k) invertible/well-conditioned.
        # Then we precompute inv(A1) and BA1 = B @ A1 to avoid runtime inverses.
        if args.mode == "skip-only":
            # A = v^T (k x din), B = u^T (dout x k)
            A = v.t().contiguous()
            B = u.t().contiguous()
            din = A.shape[1]

            # Heuristic permutation: sort columns by L2 norm descending.
            with torch.no_grad():
                col_norm = torch.norm(A.float(), dim=0)
                perm = torch.argsort(col_norm, descending=True)

                perm_k = perm[:k]
                A1 = A.index_select(1, perm_k)  # (k x k)
                eps = 1e-3
                I = torch.eye(k, device=A1.device, dtype=A1.dtype)
                try:
                    invA1 = torch.linalg.inv(A1 + eps * I)
                except Exception:
                    invA1 = torch.linalg.pinv(A1 + eps * I)

                BA1 = B @ A1  # (dout x k)

            # Save to CPU to reduce GPU peak memory.
            torch.save(perm.to(torch.int64).cpu(), os.path.join(dump_dest, f"{name}.skip_perm"))
            torch.save(invA1.to(torch.bfloat16).cpu(), os.path.join(dump_dest, f"{name}.skip_invA1"))
            torch.save(BA1.to(torch.bfloat16).cpu(), os.path.join(dump_dest, f"{name}.skip_BA1"))

        torch.save(u, os.path.join(dump_dest, f"{name}.wu"))
        torch.save(v, os.path.join(dump_dest, f"{name}.wv"))
        print(f"{name} {k} tok/last-k wu wv saved.")
        active_params -= module.weight.numel() - v.numel() - u.numel()
    compression_rate = 1 - active_params / model_params
    print(f"Compression rate: {compression_rate:.4f}")
    # """
    
    pruned_layer_idx_list = [i for i in range(model.config.num_hidden_layers)]    # 2, 34
    helper.apply_sola_to_model(dump_dest, pruned_layer_idx_list, desired_ranks, model, False)
    utils.clear_torch_cache()
    print(f'Appling Done')
    
    model.eval()
    setup_seed(args.seed)
    
    # torch.save(model.state_dict(), f'{model_path.split("/")[-1]}_{target_rate}.pth')
    # print(f'Model saved')
    
    ppl = utils.eval_ppl(model, tokenizer)
    print('Decomposed ppl: ', ppl)

    # Save a small metric file for tracking (avoid saving large intermediates).
    result_subdir = os.path.join(args.result_root, "SkipCat_results")
    os.makedirs(result_subdir, exist_ok=True)
    timestamp = int(time.time())
    result_path = os.path.join(
        result_subdir,
        f"qwen3-8b_{args.mode}_tr{target_rate:.3f}_seed{args.seed}_{timestamp}.json",
    )
    with open(result_path, "w") as f:
        json.dump(
            {
                "model": model_path,
                "mode": args.mode,
                "target_rate": target_rate,
                "compression_rate": float(compression_rate),
                "ppl": float(ppl),
                "calib_prompts_json": args.calib_prompts_json,
                "calib_num": len(prompts),
                "seed": args.seed,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"Saved metrics to: {result_path}")
    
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
