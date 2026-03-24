import os
import re
import gc
import time
import json
import pickle
import torch
import transformers
# import lm_eval
import numpy as np
import pandas as pd
from tqdm import tqdm
from enum import Enum
from datasets import load_dataset
from torch.utils.data.dataset import Dataset
from typing import Any, Union, Dict
from transformers import OPTPreTrainedModel, LlamaPreTrainedModel, MistralPreTrainedModel, Qwen3PreTrainedModel
import copy
import random
import matplotlib.pyplot as plt
import itertools


def get_test_data(name, tokenizer, seq_len=2048, batch_size = 4):
    class IndexDataset(Dataset):
        def __init__(self, tensors):
            self.tensors = tensors

        def __getitem__(self, index):
            return self.tensors[index]

        def __len__(self):
            return len(self.tensors)
    ####
    def process_data(samples, tokenizer, seq_len, field_name):
        test_ids = tokenizer("\n\n".join(samples[field_name]), return_tensors='pt').input_ids[0]
        test_ids_batch = []
        nsamples = test_ids.numel() // seq_len

        for i in range(nsamples):
            batch = test_ids[(i * seq_len):((i + 1) * seq_len)]
            test_ids_batch.append(batch)
        test_ids_batch = torch.stack(test_ids_batch)
        return IndexDataset(tensors=test_ids_batch)
    ####
    if 'wikitext2' in name:
        test_data = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
        test_dataset = process_data(test_data, tokenizer, seq_len, 'text')
    if 'ptb' in name:
        test_data = load_dataset('ptb_text_only', 'penn_treebank', split='test')
        test_dataset = process_data(test_data, tokenizer, seq_len, 'sentence')
    elif 'c4' in name:
        test_data = load_dataset("json", data_files="utils/c4-validation.json")['train']
        test_dataset = process_data(test_data[0:2000], tokenizer, seq_len, 'text')
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return test_loader

MATH_PROMPT = \
        "Below is an instruction that describes a task. " \
        "Write a response that appropriately completes the request.\n\n" \
        "### Instruction:\n{instruction}\n\n### Response: Let's think step by step."

MATH_REASONING_TEST_SUITE = {
    # /home/xinhao/sola/
    "AddSub": {'file_path': "data/math_reasoning/AddSub/test.json"},
    "AQuA": {'file_path': "data/math_reasoning/AQuA/test.json"},
    "MAWPS": {"file_path": "data/math_reasoning/mawps/test.json"},
    "SVAMP": {"file_path": "data/math_reasoning/SVAMP/test.json"},
    "gsm8k": {"file_path": "data/math_reasoning/gsm8k/test.json"},
    "SingleEq": {"file_path": "data/math_reasoning/SingleEq/test.json"}
}

def generate_sample(model, tokenizer: transformers.PreTrainedTokenizer, prompts, max_new_tokens=256):
    current_device = torch.cuda.current_device()
    input_ids = tokenizer(prompts, padding=True, return_tensors="pt").to(current_device)

    generation_config = transformers.GenerationConfig(
        # temperature=0.1,
        # top_p=0.75,
        # top_k=40,
        # num_beams=2,
        do_sample=False,  # True
    )
    with torch.no_grad():
        generated_ids = model.generate(**input_ids,
                                       generation_config=generation_config,
                                       max_new_tokens=max_new_tokens,
                                       pad_token_id=tokenizer.eos_token_id)
    output_text = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
    return output_text


def extract_answer_letter(completion: str) -> str:
    sentence_ = completion.strip()
    pred_answers = re.findall(r'A|B|C|D|E', sentence_)
    if pred_answers:
        if not pred_answers:
            return ''
        return pred_answers[0]
    else:
        return ''

def extract_answer_number(completion):
    completion = completion.replace(',', '')
    pred = [s for s in re.findall(r'-?\d+\.?\d*', completion)]
    if not pred:
        return float("inf")
    pred_answer = float(pred[-1])
    
    if isinstance(pred_answer, str):
        try:
            pred_answer = float(pred_answer)
        except ValueError as e:
            pred_answer = float('inf')
    return pred_answer

INVALID_ANS = "[invalid]"

def is_correct(completion, answer, dataset_name):
    if dataset_name == "AQuA":
        pred = extract_answer_letter(completion)
        return pred == answer
    else:
        ans = answer
        if isinstance(ans, str):
            ans = float(ans)
    assert ans != INVALID_ANS, "No ground truth answer found in the document."
    return abs(extract_answer_number(completion) - ans) < 1e-3


def eval_math(model, tokenizer, dataset_name, batch_size=4):
    if dataset_name in MATH_REASONING_TEST_SUITE:
        test = load_dataset("json", data_files=MATH_REASONING_TEST_SUITE[dataset_name]["file_path"])
        test = test['train']  # designate the split
    else:
        raise NotImplementedError(f"Unsupported dataset {dataset_name}")

    model.eval()

    acc_res = []
    dataset_size = len(test)
    for i in tqdm(range(0, dataset_size, batch_size), desc="Generating answers"):
        start = i
        end = min(dataset_size, i + batch_size)
        prompts = [MATH_PROMPT.format(instruction=test[start + idx]["instruction"]) for idx in range(end - start)]
        answers = [test[start + idx]["answer"] for idx in range(end - start)]
        completions = generate_sample(model, tokenizer, prompts)
        for completion, answer in zip(completions, answers):
            acc = is_correct(completion.split("### Response:")[1].strip(), answer, dataset_name)
            acc_res.append(acc)

    accuracy = np.mean(acc_res)
    print(f"{dataset_name} Accracy:", accuracy, flush=True)
    return accuracy

def svd_llm_get_test_data(name, tokenizer, seq_len=2048, batch_size = 4):
    from torch.utils.data.dataset import Dataset
    class IndexDataset(Dataset):
        def __init__(self, tensors):
            self.tensors = tensors

        def __getitem__(self, index):
            return self.tensors[index]

        def __len__(self):
            return len(self.tensors)
    ####
    def process_data(samples, tokenizer, seq_len, field_name):
        test_ids = tokenizer("\n\n".join(samples[field_name]), return_tensors='pt').input_ids[0]
        test_ids_batch = []
        nsamples = test_ids.numel() // seq_len

        for i in range(nsamples):
            batch = test_ids[(i * seq_len):((i + 1) * seq_len)]
            test_ids_batch.append(batch)
        test_ids_batch = torch.stack(test_ids_batch)
        return IndexDataset(tensors=test_ids_batch)
    ####
    if 'wikitext2' in name:
        test_data = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
        test_dataset = process_data(test_data, tokenizer, seq_len, 'text')
    if 'ptb' in name:
        test_data = load_dataset('ptb_text_only', 'penn_treebank', split='test')
        test_dataset = process_data(test_data, tokenizer, seq_len, 'sentence')
    elif 'c4' in name:
        test_data = load_dataset("json", data_files="utils/c4-validation.json")['train']
        test_dataset = process_data(test_data[0:2000], tokenizer, seq_len, 'text')
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return test_loader

@torch.no_grad()
def svd_llm_ppl_eval(model, tokenizer, datasets=['wikitext2', 'ptb', 'c4'], model_seq_len=2048, batch_size=32, device="cuda"):
    model.eval()
    ppls = {}
    for dataset in datasets:
        test_loader = svd_llm_get_test_data(dataset, tokenizer, seq_len=model_seq_len, batch_size = batch_size)
        nlls = []
        for batch in tqdm(test_loader):
            batch = batch.to(infer_device())
            output = model(batch, use_cache=False)
            lm_logits = output.logits
            if torch.isfinite(lm_logits).all():
                shift_logits = lm_logits[:, :-1, :].contiguous()
                shift_labels = batch[:, 1:].contiguous()
                
                loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
                loss = loss_fct(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.view(-1))
                nlls.append(loss)
        ppl = np.exp(torch.cat(nlls, dim=-1).mean().item())
        ppls[dataset] = ppl
    print("PPL after pruning: {}".format(ppls))
    print("Weight Memory: {} MiB\n".format(torch.cuda.memory_allocated()/1024/1024))

def get_wikitext2(nsamples, seed, seqlen, tokenizer, data_name, dataset_cache_dir=None):
    import random
    random.seed(seed)
    
    if data_name == 'wiki':
        traindata = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    else:
        data_files = {"train": "en/c4-validation.*.json.gz"}
        traindata = load_dataset("allenai/c4", data_files=data_files, split="train")
    tot_text = "\n\n".join(traindata["text"])
    
    traindataset = []
    for s in range(nsamples + 1):
        i = random.randint(0, len(tot_text) - seqlen - 1)
        j = i + seqlen * 10
        trainenc = tokenizer(tot_text[i:j], return_tensors="pt")
        if trainenc.input_ids.shape[1] < seqlen:
            s = s - 1
            continue
        if s != 0:
            traindataset.append(original_text)
        inp = trainenc.input_ids[:, :seqlen]
        original_text = tokenizer.decode(inp[0].tolist(), skip_special_tokens=True)
    
    return traindataset


def infer_device() -> torch.device:
    """
    自动选择内存剩余最多的GPU。
    如果没有可用的GPU，则返回CPU。
    """
    if not torch.cuda.is_available():
        return torch.device("cpu")
    # 获取所有GPU的内存使用情况
    max_free_memory = -1
    best_device_index = -1
    for i in range(torch.cuda.device_count()):
        current_device = torch.device(f"cuda:{i}")
        torch.cuda.set_device(current_device)
        free_memory = torch.cuda.get_device_properties(i).total_memory - torch.cuda.memory_allocated()
        if free_memory > max_free_memory:
            max_free_memory = free_memory
            best_device_index = i
    if best_device_index == -1:
        return torch.device("cpu")
    else:
        return torch.device(f"cuda:{best_device_index}")

def clear_torch_cache() -> None:
    gc.collect()
    torch.cuda.empty_cache()

def get_uv(u, s, v, k):
    svd_u = u[:, :k]
    svd_s = s[:k]
    svd_v = v[:k, :]
    sqrt_s = torch.diag(torch.sqrt(svd_s))
    if svd_u.device != sqrt_s.device:
        print('svd u s device: ', svd_u.device, sqrt_s.device)
        svd_u = svd_u.to(sqrt_s.device)
    if sqrt_s.device != svd_v.device:
        print('svd s v device: ', sqrt_s.device, svd_v.device)
        svd_v = svd_v.to(sqrt_s.device)
    
    # truncated
    svd_u_b = u[:, k:]
    svd_s_b = s[k:]
    svd_v_b = v[k:, :]
    sqrt_s_b = torch.diag(torch.sqrt(svd_s_b))
    if svd_u_b.device != sqrt_s_b.device:
        print('svd u s bias device: ', svd_u_b.device, sqrt_s_b.device)
        svd_u_b = svd_u_b.to(sqrt_s_b.device)
    if sqrt_s_b.device != svd_v_b.device:
        print('svd s v bias device: ', sqrt_s_b.device, svd_v_b.device)
        svd_v_b = svd_v_b.to(sqrt_s_b.device)
    
    u=(svd_u @ sqrt_s).T
    v=(sqrt_s @ svd_v).T
    u_b = (svd_u_b @ sqrt_s_b).T
    v_b = (sqrt_s_b @ svd_v_b).T
    
    svd_u = sqrt_s = svd_v = svd_u_b = sqrt_s_b = svd_v_b = None
    clear_torch_cache()
    return u, v

class HelperState(Enum):
    KEY = 10000

    Collecting = 0
    Inference = 1

    Invalid = 9999


HelperState.KEY.label = "HelperState"
HelperState.Collecting.label = "Helper-Data-Collection"  # hook forward() to collect data
HelperState.Inference.label = "Helper-Ready-Inference"    # with updated forward()

class HelperState(Enum):
    KEY = 10000

    Collecting = 0
    Inference = 1

    Invalid = 9999


HelperState.KEY.label = "HelperState"
HelperState.Collecting.label = "Helper-Data-Collection"  # hook forward() to collect data
HelperState.Inference.label = "Helper-Ready-Inference"    # with updated forward()


class HelperCollectState(Enum):
    KEY = 10001

    Pre = 0
    Post = 1
    End = 2

    Invalid = 9999


HelperCollectState.KEY.label = "HelperCollectState"
HelperCollectState.Pre.label = "HelperCollectState-Pre"
HelperCollectState.Post.label = "HelperCollectState-Post"
HelperCollectState.End.label = "HelperCollectState-End"

def set_helper_state(model, state: HelperState) -> None:
    setattr(model, HelperState.KEY.label, state)


HELPER_SUPPORT_MODEL_LIST = (LlamaPreTrainedModel, OPTPreTrainedModel, MistralPreTrainedModel, Qwen3PreTrainedModel)
HELPER_SUPPORT_MODEL_TYPES = Union[LlamaPreTrainedModel, OPTPreTrainedModel, MistralPreTrainedModel, Qwen3PreTrainedModel]


# https://pypi.org/project/lm-eval/0.0.1/
TASK_METRIC_MAP = {
    "piqa": "acc_norm,none",
    "arc_challenge": "acc_norm,none",
    "arc_easy": "acc_norm,none",
    "hellaswag": "acc_norm,none",
    "winogrande": "acc,none",
    "boolq": "acc,none",
    'wsc': 'acc,none',
    "openbookqa": "acc_norm,none"
}

def calculate_avg_accuracy(task_names: str, results: dict) -> float:
    n_tasks = len(task_names)
    acc_cumul = sum(result.get(TASK_METRIC_MAP[task]) for task, result in results.items() if 'mmlu' not in task)

    questions_per_mmlu_task = {
        task_name: lm_eval.tasks.get_task_dict([task_name])[task_name].dataset["test"].num_rows
        for task_name in task_names
        if 'mmlu' in task_name
    }

    if not questions_per_mmlu_task:
        return acc_cumul / n_tasks

    # Calculate average accuracy for mmlu tasks, weighted by number of questions in each task
    acc_mmlu = sum(
        result.get(TASK_METRIC_MAP[task]) * questions_per_mmlu_task[task]
        for task, result in results.items()
        if 'mmlu' in task
    )
    acc_mmlu_avg = acc_mmlu / sum(questions_per_mmlu_task.values())

    return (acc_cumul + acc_mmlu_avg) / (n_tasks - len(questions_per_mmlu_task) + 1)


def easy_dump(obj, dest, label):
    with open(os.path.join(dest, f"{label}.pkl"), "wb") as f:
        pickle.dump(obj, f)

    # also dump as json if it is a dict
    if isinstance(obj, dict):
        with open(os.path.join(dest, f"{label}.json"), "w") as f:
            f.write(json.dumps(obj, indent=4))
            
def make_run_dir(outdir: Union[str, os.PathLike], desc: str) -> str:
    """Reject modernity, return to automatically create the run dir."""
    # Pick output directory.
    prev_run_dirs = []
    if os.path.isdir(outdir):  # sanity check, but click.Path() should clear this one
        prev_run_dirs = [x for x in os.listdir(outdir) if os.path.isdir(os.path.join(outdir, x))]
    prev_run_ids = [re.match(r'^\d+', x) for x in prev_run_dirs]
    prev_run_ids = [int(x.group()) for x in prev_run_ids if x is not None]
    cur_run_id = max(prev_run_ids, default=-1) + 1  # start with 00000
    run_dir = os.path.join(outdir, f'{cur_run_id:05d}-{desc}')
    os.makedirs(run_dir, exist_ok=False)  # make sure it doesn't already exist
    return run_dir

class EasyDict(dict):
    """Convenience class that behaves like a dict but allows access with the attribute syntax."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def __delattr__(self, name: str) -> None:
        del self[name]

DEFAULT_PAD_TOKEN = "[PAD]"
def smart_tokenizer_and_embedding_resize(
    special_tokens_dict: Dict,
    tokenizer: transformers.PreTrainedTokenizer,
    model: transformers.PreTrainedModel,
):
    """Resize tokenizer and embedding.

    Note: This is the unoptimized version that may make your embedding size not be divisible by 64.
    """
    num_new_tokens = tokenizer.add_special_tokens(special_tokens_dict)
    model.resize_token_embeddings(len(tokenizer))
    
    if num_new_tokens > 0:
        input_embeddings_data = model.get_input_embeddings().weight.data
        output_embeddings_data = model.get_output_embeddings().weight.data

        input_embeddings_avg = input_embeddings_data[:-num_new_tokens].mean(dim=0, keepdim=True)
        output_embeddings_avg = output_embeddings_data[:-num_new_tokens].mean(dim=0, keepdim=True)

        input_embeddings_data[-num_new_tokens:] = input_embeddings_avg
        output_embeddings_data[-num_new_tokens:] = output_embeddings_avg

subcategories = {
    "abstract_algebra": ["math"],
    "anatomy": ["health"],
    "astronomy": ["physics"],
    "business_ethics": ["business"],
    "clinical_knowledge": ["health"],
    "college_biology": ["biology"],
    "college_chemistry": ["chemistry"],
    "college_computer_science": ["computer science"],
    "college_mathematics": ["math"],
    "college_medicine": ["health"],
    "college_physics": ["physics"],
    "computer_security": ["computer science"],
    "conceptual_physics": ["physics"],
    "econometrics": ["economics"],
    "electrical_engineering": ["engineering"],
    "elementary_mathematics": ["math"],
    "formal_logic": ["philosophy"],
    "global_facts": ["other"],
    "high_school_biology": ["biology"],
    "high_school_chemistry": ["chemistry"],
    "high_school_computer_science": ["computer science"],
    "high_school_european_history": ["history"],
    "high_school_geography": ["geography"],
    "high_school_government_and_politics": ["politics"],
    "high_school_macroeconomics": ["economics"],
    "high_school_mathematics": ["math"],
    "high_school_microeconomics": ["economics"],
    "high_school_physics": ["physics"],
    "high_school_psychology": ["psychology"],
    "high_school_statistics": ["math"],
    "high_school_us_history": ["history"],
    "high_school_world_history": ["history"],
    "human_aging": ["health"],
    "human_sexuality": ["culture"],
    "international_law": ["law"],
    "jurisprudence": ["law"],
    "logical_fallacies": ["philosophy"],
    "machine_learning": ["computer science"],
    "management": ["business"],
    "marketing": ["business"],
    "medical_genetics": ["health"],
    "miscellaneous": ["other"],
    "moral_disputes": ["philosophy"],
    "moral_scenarios": ["philosophy"],
    "nutrition": ["health"],
    "philosophy": ["philosophy"],
    "prehistory": ["history"],
    "professional_accounting": ["other"],
    "professional_law": ["law"],
    "professional_medicine": ["health"],
    "professional_psychology": ["psychology"],
    "public_relations": ["politics"],
    "security_studies": ["politics"],
    "sociology": ["culture"],
    "us_foreign_policy": ["politics"],
    "virology": ["health"],
    "world_religions": ["philosophy"],
}

categories = {
    "STEM": ["physics", "chemistry", "biology", "computer science", "math", "engineering"],
    "humanities": ["history", "philosophy", "law"],
    "social sciences": ["politics", "culture", "economics", "geography", "psychology"],
    "other (business, health, misc.)": ["other", "business", "health"],
}

choices = ["A", "B", "C", "D"]


def format_subject(subject):
    l = subject.split("_")
    s = ""
    for entry in l:
        s += " " + entry
    return s

def format_example(df, idx, include_answer=True):
    prompt = df.iloc[idx, 0]
    k = df.shape[1] - 2
    for j in range(k):
        prompt += "\n{}. {}".format(choices[j], df.iloc[idx, j + 1])
    prompt += "\nAnswer:"
    if include_answer:
        prompt += " {}\n\n".format(df.iloc[idx, k + 1])
    return prompt


def gen_prompt(train_df, subject, k=-1):
    prompt = "The following are multiple choice questions (with answers) about {}.\n\n".format(
        format_subject(subject)
    )
    if k == -1:
        k = train_df.shape[0]
    for i in range(k):
        prompt += format_example(train_df, i)
    return prompt


@torch.no_grad()
def evaluate_subject(subject, model, tokenizer, ntrain, dev_df, test_df):
    cors = []
    all_probs = []
    answers = choices[: test_df.shape[1] - 2]

    for i in tqdm(range(test_df.shape[0]), desc=subject):
        # get prompt and make sure it fits
        k = ntrain
        prompt_end = format_example(test_df, i, include_answer=False)
        train_prompt = gen_prompt(dev_df, subject, k)
        prompt = train_prompt + prompt_end
        
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)

        while input_ids.shape[-1] > 2048:
            k -= 1
            train_prompt = gen_prompt(dev_df, subject, k)
            prompt = train_prompt + prompt_end
            input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(
                model.device
            )

        label = test_df.iloc[i, test_df.shape[1] - 1]

        logits = model(input_ids=input_ids).logits[0, -1]

        probs = (
            torch.nn.functional.softmax(
                torch.tensor(
                    [
                        logits[tokenizer("A").input_ids[-1]],
                        logits[tokenizer("B").input_ids[-1]],
                        logits[tokenizer("C").input_ids[-1]],
                        logits[tokenizer("D").input_ids[-1]],
                    ]
                ).float(),
                dim=0,
            )
            .detach()
            .cpu()
            .numpy()
        )
        pred = {0: "A", 1: "B", 2: "C", 3: "D"}[np.argmax(probs)]

        cor = pred == label
        cors.append(cor)
        all_probs.append(probs)

    acc = np.mean(cors)
    cors = np.array(cors)

    all_probs = np.array(all_probs)
    print("Average accuracy {:.3f} - {}".format(acc, subject))

    return cors, acc, all_probs

def eval_mmlu(model, tokenizer, ntrain, data_dir):
    subjects = sorted(
        [
            f.split("_test.csv")[0]
            for f in os.listdir(os.path.join(data_dir, "test"))
            if "_test.csv" in f
        ]
    )

    all_cors = []
    subcat_cors = {
        subcat: [] for subcat_lists in subcategories.values() for subcat in subcat_lists
    }
    cat_cors = {cat: [] for cat in categories}
    
    start_time = time.time()
    for subject in subjects:
        dev_df = pd.read_csv(
            os.path.join(data_dir, "dev", subject + "_dev.csv"), header=None
        )[: ntrain]
        test_df = pd.read_csv(
            os.path.join(data_dir, "test", subject + "_test.csv"), header=None
        )

        cors, acc, probs = evaluate_subject(subject, model, tokenizer, ntrain, dev_df, test_df)
        subcats = subcategories[subject]
        for subcat in subcats:
            subcat_cors[subcat].append(cors)
            for key in categories.keys():
                if subcat in categories[key]:
                    cat_cors[key].append(cors)
        all_cors.append(cors)

    results = {"subcategories": {}, "categories": {}}
    for subcat in subcat_cors:
        subcat_acc = np.mean(np.concatenate(subcat_cors[subcat]))
        results["subcategories"][subcat] = subcat_acc
        print("Average accuracy {:.3f} - {}".format(subcat_acc, subcat))

    for cat in cat_cors:
        cat_acc = np.mean(np.concatenate(cat_cors[cat]))
        results["categories"][cat] = cat_acc
        print("Average accuracy {:.3f} - {}".format(cat_acc, cat))
    weighted_acc = np.mean(np.concatenate(all_cors))
    results["weighted_accuracy"] = weighted_acc
    print("Average accuracy: {:.3f}".format(weighted_acc))

    end_time = time.time()
    results["cost_time"] = end_time - start_time
    
    return results

def eval_ppl(model, tokenizer):
    model.eval()
    # Reduce eval window to avoid OOM when GPU memory is contested.
    max_length = 2048
    stride = 2048
    test = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")["text"]
    nlls = []
    encodings = tokenizer("\n\n".join(test), return_tensors="pt")
    seq_len = encodings.input_ids.size(1)
    prev_end_loc = 0
    for begin_loc in tqdm(range(0, seq_len, stride)):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc  # may be different from stride on last loop
        input_ids = encodings.input_ids[:, begin_loc:end_loc].to(model.device)
        target_ids = input_ids.clone()
        target_ids[:, :-trg_len] = -100
        with torch.no_grad():
            outputs = model(input_ids, labels=target_ids)
            # loss is calculated using CrossEntropyLoss which averages over valid labels
            # N.B. the model only calculates loss over trg_len - 1 labels, because it internally shifts the labels
            # to the left by 1.
            neg_log_likelihood = outputs.loss
        nlls.append(neg_log_likelihood)
        prev_end_loc = end_loc
        if end_loc == seq_len:
            break
    ppl = torch.exp(torch.stack(nlls).mean())
    return ppl
