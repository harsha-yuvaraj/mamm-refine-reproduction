"""Shared code: prompts, the local 4-bit model, parsing and data helpers.
Prompts are copied verbatim from https://github.com/meetdavidwan/mammrefine (src/prompts.py).
"""
import contextlib
import hashlib
import json
import os
import re

# ---------------------------------------------------------------- prompts (authors')
VERIFICATION_PROMPT = """Document: {document}
Sentence: {sentence}
Determine if the sentence is factually consistent with the document provided above. A sentence is factually consistent if it can be entailed (either stated or implied) by the document. Please briefly explain the reason within 50 words. Output your answer in json format, with the format as follows: {{"reasoning": "", "answer": ""}}. Please strictly output in JSON format. Only answer yes or no in the "answer" field."""

VERIFICATION_DEBATE_PROMPT = """Document: {document}
Sentence: {sentence}

Determine if the sentence is factually consistent with the document provided above. A sentence is factually consistent if it can be entailed (either stated or implied) by the document. Please briefly explain the reason within 50 words. Output your answer in json format, with the format as follows: {{"reasoning": "", "answer": ""}}. Please strictly output in JSON format. Only answer yes or no in the "answer" field.

Carefully review the following solutions from other agents as additional information, and provide your own answer and step-by-step reasoning to the question.

{agent_answers}"""

CRITIQUE_PROMPT = """I summarized the following document on the topic: '{topic}':
{document}

Summary of the above document on topic '{topic}':
{summary}

Reason about the factually inconsistent span in the sentence. A span is factually inconsistent if it cannot be substantiated by the document. Give reasons for the factual inconsistency, point to the error span by stating "The error span: <span from sentence>" and end your answer with a suggested fix to the summary."""

CRITIQUE_DEBATE_INITIAL_PROMPT = """I summarized the following document on the topic: '{topic}':
{document}

Summary of the above document on topic '{topic}':
{summary}

Reason about the factually inconsistent span in the sentence. A span is factually inconsistent if it cannot be substantiated by the document. Give reasons for the factual inconsistency, point to the error span by stating "The error span: <span from sentence>" and end your answer with a suggested fix to the summary.

## Response 1:
{response1}

## Response 2:
{response2}

Select the best response that best identifies the factually inconsistent span in the sentence and provides a suggested fix to the summary. Please briefly explain the reason within 50 words. Output your answer in json format, with the format as follows: {{"reasoning": "", "answer": ""}}. Please strictly output in JSON format. Only answer 1 or 2 in the "answer" field."""

CRITIQUE_DEBATE_PROMPT = """Document: {document}
Summary of the above document on topic '{topic}':
{summary}

Reason about the factually inconsistent span in the sentence. A span is factually inconsistent if it cannot be substantiated by the document. Give reasons for the factual inconsistency, point to the error span by stating "The error span: <span from sentence>" and end your answer with a suggested fix to the summary.

## Response 1:
{response1}

## Response 2:
{response2}

Select the best response that best identifies the factually inconsistent span in the sentence and provides a suggested fix to the summary. Please briefly explain the reason within 50 words. Output your answer in json format, with the format as follows: {{"reasoning": "", "answer": ""}}. Please strictly output in JSON format. Only answer 1 or 2 in the "answer" field.

Carefully review the following solutions from other agents as additional information, and provide your own answer and step-by-step reasoning to the question.

{agent_answers}"""

REFINEMENT_PROMPT = """I summarized the following document on the topic '{topic}':
{document}

Summary of the above document on topic '{topic}':
{summary}

Feedback for the above summary:
{feedback}

Edit the user response such that the refinement doesn't have any errors mentioned in the feedback. Make the minimum number of changes when doing the refinement. Do not include a preamble."""

REFINEMENT_DEBATE_INITIAL_PROMPT = """Document: {document}

Summarize the provided document focusing on "{topic}". The summary should be less than 50 words in length.

## Response 1:
{response1}

## Response 2:
{response2}

Select the best summary that contains the least amount of factual inconsistencies. Consistency in this context implies that all information presented in the summary is substantiated by the document. Please briefly explain the reason within 50 words. Output your answer in json format, with the format as follows: {{"reasoning": "", "answer": ""}}. Please strictly output in JSON format. Only answer 1 or 2 in the "answer" field."""

REFINEMENT_DEBATE_PROMPT = """Document: {document}

Summarize the provided document focusing on "{topic}". The summary should be less than 50 words in length.

## Response 1:
{response1}

## Response 2:
{response2}

Select the best summary that contains the least amount of factual inconsistencies. Consistency in this context implies that all information presented in the summary is substantiated by the document. Please briefly explain the reason within 50 words. Output your answer in json format, with the format as follows: {{"reasoning": "", "answer": ""}}. Please strictly output in JSON format. Only answer 1 or 2 in the "answer" field.

Carefully review the following solutions from other agents as additional information, and provide your own answer and step-by-step reasoning to the question.

{agent_answers}"""

# ---------------------------------------------------------------- models
# Kaggle model handles
MODEL_HANDLES = {
    "qwen": "qwen-lm/qwen-3/transformers/8b",
    "gemma": "google/gemma-4/transformers/gemma-4-12b-it",
}
# Hugging Face repos, for models not on Kaggle (no login needed)
HF_REPOS = {
    "ministral": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
}

# Only for self-consistency and same-model debates. Everything else is greedy.
# top_k comes from each model's own generation config.
SAMPLE_KW = dict(temperature=0.7, top_p=0.95)


def model_path(name):
    """A local directory, a Hugging Face download, a model attached to the Kaggle notebook,
    or a kagglehub download."""
    if os.path.isdir(name):
        return name
    if name in HF_REPOS:
        from huggingface_hub import snapshot_download
        # skip consolidated.safetensors, a second 18 GB copy of the weights
        return snapshot_download(HF_REPOS[name], allow_patterns=["*.json", "*.jinja", "model-*.safetensors"])
    handle = MODEL_HANDLES.get(name, name)
    import glob
    owner, model, framework, variation = handle.split("/")
    for base in ("/kaggle/input/models", "/kaggle/input"):
        found = sorted(glob.glob(f"{base}/**/{model}/{framework}/{variation}/*/config.json", recursive=True))
        if found:
            return os.path.dirname(found[-1])  # latest attached version
    import kagglehub
    return kagglehub.model_download(handle)


class LocalModel:
    """4-bit (nf4) chat model, thinking off. Calls are cached on disk so a crashed run can resume."""

    def __init__(self, name, cache_file=None, max_new_tokens=1000, device=None):
        """device: None for all visible GPUs, or a GPU index"""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

        set_seed(0)  # same samples on a rerun
        self.torch = torch
        self.name = name
        path = model_path(name)
        print(f"Loading {name} from {path} in 4-bit (device={device}) ...", flush=True)
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                   bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
        self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        kw = dict(quantization_config=quant, trust_remote_code=True,
                  device_map="auto" if device is None else {"": device})
        try:
            self.model = AutoModelForCausalLM.from_pretrained(path, **kw)
        except ValueError:
            # Ministral 3 is an image-text model with no causal LM class, used here with text only
            from transformers import AutoModelForImageTextToText
            self.model = AutoModelForImageTextToText.from_pretrained(path, **kw)
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.cache = DiskCache(cache_file)

    def _chat(self, prompt):
        messages = [{"role": "user", "content": prompt}]
        try:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except Exception:
            return f"User: {prompt}\nAssistant: "

    def run(self, prompt, sample=False, n=1, tag=""):
        """Returns a list of n responses. Greedy unless sample is True."""
        assert sample or n == 1
        key = DiskCache.key(self.name, prompt, sample, n, tag)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        text = self._chat(prompt)
        inputs = self.tokenizer(text=text, return_tensors="pt").to(self.model.device)
        gen = dict(max_new_tokens=self.max_new_tokens)
        if sample:
            gen.update(do_sample=True, num_return_sequences=n, **SAMPLE_KW)
        else:
            gen.update(do_sample=False)
        on_gpu = self.model.device.type == "cuda"
        gpu = self.torch.cuda.device(self.model.device) if on_gpu else contextlib.nullcontext()
        with self.torch.no_grad(), gpu:
            try:
                out = self.model.generate(**inputs, **gen)
            except self.torch.cuda.OutOfMemoryError:
                if n == 1:
                    raise
                # not enough memory for n sequences at once, sample them one by one
                self.torch.cuda.empty_cache()
                gen["num_return_sequences"] = 1
                out = [o for _ in range(n) for o in self.model.generate(**inputs, **gen)]
        start = inputs["input_ids"].shape[1]
        responses = [self.tokenizer.decode(o[start:], skip_special_tokens=True).strip() for o in out]
        self.cache.put(key, responses)
        return responses


class DiskCache:
    def __init__(self, path):
        self.path = path
        self.data = {}
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                        self.data[row["k"]] = row["v"]
                    except json.JSONDecodeError:
                        pass  # half-written line from a crash
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    @staticmethod
    def key(*parts):
        return hashlib.sha1(json.dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()

    def get(self, k):
        return self.data.get(k)

    def put(self, k, v):
        self.data[k] = v
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"k": k, "v": v}, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- parsing
def parse_json_response(response):
    """Authors' parser: strip code fences, parse the outer {...}"""
    if not response:
        return None
    try:
        r = response.strip()
        if r.startswith("```json"):
            r = r[7:]
        if r.endswith("```"):
            r = r[:-3]
        start, end = r.find("{"), r.rfind("}") + 1
        if start != -1 and end != 0:
            return json.loads(r[start:end].replace("\n", "").strip())
    except (json.JSONDecodeError, ValueError):
        return None
    return None


def parse_verification(response):
    """A yes/no verification dict, or None if the response can't be used."""
    parsed = parse_json_response(response)
    if isinstance(parsed, dict) and "answer" in parsed and "reasoning" in parsed:
        answer = str(parsed["answer"]).strip().lower()
        if answer in ("yes", "no"):
            return {"answer": answer, "reasoning": str(parsed["reasoning"]), "raw_response": response}
    return None


def parse_choice(response):
    """RERANK vote (1 or 2) or None. Same regex as the authors."""
    m = re.search(r"\{.*\}", response or "", re.DOTALL)
    if not m:
        return None
    try:
        parsed = json.loads(m.group(0))
        answer = str(parsed["answer"]).strip()
        if answer in ("1", "2"):
            return {"answer": int(answer), "reasoning": str(parsed.get("reasoning", ""))}
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    return None


def clean_summary(text):
    """Drops a header line the model copied from the prompt, such as
    "Summary of the above document on topic 'X':", and keeps the summary below it."""
    text = (text or "").strip()
    first, _, rest = text.partition("\n")
    head = first.strip().strip("*#").strip()
    if rest.strip() and head.endswith(":") and len(head) < 150 and \
            re.search(r"summary|refine|revis|edit|response|here is", head, re.I):
        return rest.strip()
    return text


def format_agent_answers(verifications):
    """Authors' format for the other agents' answers in the debate prompt"""
    lines = []
    for i, v in enumerate(verifications):
        if v and "answer" in v and "reasoning" in v:
            reasoning = str(v["reasoning"]).strip()
            for prefix in ["no.", "no,", "no", "yes.", "yes,", "yes"]:
                if reasoning.lower().startswith(prefix):
                    reasoning = reasoning[len(prefix):].strip()
                    break
            if reasoning:
                reasoning = reasoning[0].upper() + reasoning[1:]
            lines.append(f"Agent {i+1}'s answer: {{\"reasoning\": {reasoning}, \"answer\": {v['answer']}}}")
    return "\n".join(lines)


# ---------------------------------------------------------------- data
def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def sentences(item):
    return item.get("summary_sentences") or []
