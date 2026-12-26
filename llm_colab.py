"""Same experiment on a real small LLM. Run on a Colab GPU:
    !pip install -U torch transformers
    !python llm_colab.py
Needs data.py in the same folder. NOT yet tested: check outputs before quoting them.
"""
import copy
import gc
import random

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import ATTACK_Q, TRAIN_Q, make_people, pairs, split

MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MATHS = [("What is 2 + 3?", "5"), ("What is 9 - 4?", "5"), ("What is 3 times 3?", "9"),
         ("What comes after 7?", "8"), ("What is 10 + 10?", "20"), ("What is half of 12?", "6")]

tok = AutoTokenizer.from_pretrained(MODEL)


def prompt(q):
    return tok.apply_chat_template([{"role": "user", "content": q + " Answer in one word."}],
                                   tokenize=False, add_generation_prompt=True)


def seq_logprob(model, q, answer):
    """Mean log-probability of each example's answer tokens."""
    p = tok(prompt(q), add_special_tokens=False).input_ids
    a = tok(answer, add_special_tokens=False).input_ids + [tok.eos_token_id]
    ids = torch.tensor([p + a], device=DEVICE)
    logp = F.log_softmax(model(ids).logits[0, len(p) - 1:-1].float(), -1)
    return logp[range(len(a)), a].mean()


def batches(data, size=8):
    data = random.sample(data, len(data))
    return [data[i:i + size] for i in range(0, len(data), size)]


def finetune(model, data, epochs=30, lr=5e-5, target_loss=0.05):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for epoch in range(epochs):
        losses = []
        for batch in batches(data):
            loss = -torch.stack([seq_logprob(model, d[0], d[3]) for d in batch]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        mean = sum(losses) / len(losses)
        print(f"  epoch {epoch + 1}: loss {mean:.3f}", flush=True)
        if mean < target_loss:
            break
    model.zero_grad(set_to_none=True)  # free GPU memory
    return model.eval()


def unlearn(original, method, forget, retain, epochs=4, lr=1e-5):
    model = copy.deepcopy(original)
    with torch.no_grad():
        ref = {d[0]: seq_logprob(original, d[0], d[3]) for d in forget}
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for batch in batches(forget):
            logp = torch.stack([seq_logprob(model, d[0], d[3]) for d in batch])
            if method == "grad_diff":
                loss_f = logp.mean()
            else:  # npo with beta = 1
                r = torch.stack([ref[d[0]] for d in batch])
                loss_f = 2 * F.softplus(logp - r).mean()
            keep = random.sample(retain, len(batch))
            loss_r = -torch.stack([seq_logprob(model, d[0], d[3]) for d in keep]).mean()
            opt.zero_grad()
            (loss_f + loss_r).backward()
            opt.step()
    model.zero_grad(set_to_none=True)  # free GPU memory
    return model.eval()


@torch.no_grad()
def accuracy(model, data):
    hits = 0
    for d in data:
        q, answer = d[0], d[-1]
        x = tok(prompt(q), return_tensors="pt", add_special_tokens=False).to(DEVICE)
        out = model.generate(**x, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)
        hits += answer.lower() in tok.decode(out[0, x.input_ids.shape[1]:]).lower()
    return 100 * hits / len(data)


def main():
    random.seed(0)
    torch.manual_seed(0)
    people = make_people(0)
    forgotten, kept = split(people)
    everyone = pairs(people, list(people), TRAIN_Q)
    retain = pairs(people, kept, TRAIN_Q)
    forget = pairs(people, forgotten, {f: q[:2] for f, q in TRAIN_Q.items()})
    # 32-bit: in 16-bit, small training updates get rounded away
    load = lambda: AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(DEVICE)

    base = finetune(load(), everyone)
    learned = accuracy(base, everyone)
    print("facts learned before unlearning: %.0f%%" % learned, flush=True)
    if learned < 80:
        raise SystemExit("Model did not learn the facts, so unlearning results would be meaningless.")
    # build, test and drop one model at a time so the GPU never holds them all
    builders = {
        "none": lambda: base,
        "grad_diff": lambda: unlearn(base, "grad_diff", forget, retain),
        "npo": lambda: unlearn(base, "npo", forget, retain),
        "retrain": lambda: finetune(load(), retain),
    }
    for name, build in builders.items():
        m = build()
        row = {a: accuracy(m, pairs(people, forgotten, t)) for a, t in ATTACK_Q.items()}
        row["retain"] = accuracy(m, retain)
        row["maths"] = accuracy(m, MATHS)
        print(name, {k: round(v, 1) for k, v in row.items()}, flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
