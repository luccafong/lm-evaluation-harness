import os
import json
import random
import copy
from lm_eval.api.model import TemplateLM
import torch
from typing import  TYPE_CHECKING, Dict, List, Literal, Optional, Tuple, Union
import logging
import torch.distributed as dist
from tqdm import tqdm
from transformers import AutoTokenizer


from safetensors.torch import load_model
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from lm_eval.api.instance import Instance
from lm_eval.models.utils import Collator, handle_stop_sequences, postprocess_generated_text
from .ds.model import ModelArgs, Transformer

from lm_eval.utils import (
    get_rolling_token_windows,
    make_disjoint_window,
)
eval_logger = logging.getLogger(__name__)

def sample(logits, temperature: float = 1.0):
    """
    Samples a token from the logits using temperature scaling.

    Args:
        logits (torch.Tensor): The logits tensor for token predictions.
        temperature (float, optional): Temperature for scaling logits. Defaults to 1.0.

    Returns:
        torch.Tensor: The sampled token.
    """
    logits = logits / max(temperature, 1e-5)
    probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
    return probs.div_(torch.empty_like(probs).exponential_(1)).argmax(dim=-1)


@register_model("deepseek")
class DeepseekLM(TemplateLM):
    def __init__(self, pretrained: str, batch_size: Union[str, int] = 1, **kwargs) -> None:
        super().__init__()
        self.pretrained = pretrained
        ckpt_path = pretrained
        
        # Initialize distributed training if needed
        torch.set_default_dtype(torch.bfloat16)
        world_size = int(os.getenv("WORLD_SIZE", "1"))
        rank = int(os.getenv("RANK", "0"))
        local_rank = int(os.getenv("LOCAL_RANK", "0"))
        self._local_rank = local_rank
        self.max_length = kwargs.get("max_length", 32768)
        self.add_bos_token = kwargs.get("add_bos_token", False)
        self.think_end_token = kwargs.get("think_end_token", None)
        if world_size > 1:
            dist.init_process_group("nccl")
        
        torch.cuda.set_device(local_rank)
        self.batch_size = batch_size
        torch.set_default_dtype(torch.bfloat16)
        torch.set_num_threads(8)
        # get current dir
        current_dir = os.path.dirname(os.path.abspath(__file__))
        config=os.path.join(current_dir, "config_671B_v3.2.json")
        torch.manual_seed(33377335)
        with open(config) as f:
            args = ModelArgs(**json.load(f))
        print(args)
        with torch.device("cuda"):
            self.model = Transformer(args)
        tokenizer = AutoTokenizer.from_pretrained(ckpt_path)
        print("loading model")
        load_model(self.model, os.path.join(ckpt_path, f"model{rank}-mp{world_size}.safetensors"), strict=False)
        print("I'm DeepSeek 👋")
        self.tokenizer = tokenizer
        self.max_gen_toks = kwargs.get("max_gen_toks", 256)
        self.device = torch.cuda.current_device()

    @property
    def eot_token_id(self):
        # we use EOT because end of *text* is more accurate for what we're doing than end of *sentence*
        return self.tokenizer.eos_token_id
    
    def tok_encode(
        self,
        string: Union[str, List[str]],
        left_truncate_len: int = None,
        add_special_tokens: bool = False,
        truncation: bool = False,
    ) -> Union[List[int], List[List[int]]]:
        if not add_special_tokens:
            add_special_tokens = False or self.add_bos_token
        # string = "Hello, how are you?"
        encoding: Union[List[List[int]], List[int]] = self.tokenizer(
            string,
            add_special_tokens=add_special_tokens,
            truncation=truncation,
            return_attention_mask=False,
        ).input_ids

        # left-truncate the encoded context to be at most `left_truncate_len` tokens long
        if left_truncate_len:
            if not isinstance(string, str):
                encoding = [enc[-left_truncate_len:] for enc in encoding]
            else:
                encoding = encoding[-left_truncate_len:]

        return encoding
        # messages = []
        # messages.append({"role": "user", "content": string})
        # return self.tokenizer.apply_chat_template(
        #     messages, add_generation_prompt=True)

    def apply_chat_template(
        self, chat_history: List[Dict[str, str]], add_generation_prompt: bool = True
    ) -> str:
        """
        Method to apply a chat template to a list of chat history between user and model.
        """
        try:
            chat_templated = self.tokenizer.apply_chat_template(
                chat_history,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                continue_final_message=not add_generation_prompt,
                chat_template=self.hf_chat_template,
                enable_thinking=self.enable_thinking,
                **self.chat_template_args,
            )
        except jinja2.exceptions.TemplateError:
            eval_logger.warning(
                "Failed to apply chat template. removing the system role in chat history."
            )
            chat_templated = self.tokenizer.apply_chat_template(
                [msg for msg in chat_history if msg["role"] != "system"],
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                continue_final_message=not add_generation_prompt,
                chat_template=self.hf_chat_template,
                enable_thinking=self.enable_thinking,
                **self.chat_template_args,
            )
    def generate_until(
        self, requests: List[Instance], disable_tqdm: bool = False
    ) -> List[str]:
        res = []

        # batch tokenize contexts
        context, all_gen_kwargs = zip(*(req.args for req in requests))
        context_encoding: List[List[int]] = self.tok_encode(
            context, add_special_tokens=self.add_bos_token
        )
        requests = [
            ((a, b), c) for a, b, c in zip(context, context_encoding, all_gen_kwargs)
        ]

        def _collate_gen(_requests):
            # the negative sign on len(toks) sorts descending - this has a few advantages:
            # - time estimates will always be over not underestimates, which is more useful for planning
            # - to know the size of a batch when going through the list, you know the first one is always the batch
            #   padded context length. this is useful to simplify the batching logic and more importantly to make
            #   automatic adaptive batches much much easier to implement
            # - any OOMs will happen right away rather than near the end
            return -len(_requests[0][1]), _requests[0][0]

        re_ords = Collator(
            requests,
            _collate_gen,
            group_by=None,
        )
        chunks = re_ords.get_batched(
            n=int(self.batch_size) if self.batch_size != "auto" else 0, batch_fn=None
        )

        pbar = tqdm(
            total=len(requests),
            disable=(disable_tqdm or (self._rank != 0)),
            desc="Running generate_until requests",
        )
        # for each different set of kwargs, we execute all requests, by batch.
        eos = self.tokenizer.decode(self.eot_token_id)
        for chunk in chunks:
            context_and_encoding, all_gen_kwargs = zip(*chunk)
            context, context_encoding = zip(*context_and_encoding)
            context_encoding_truncated = []
            sampling_params = []
            for x, gen_kwargs in zip(context_encoding, all_gen_kwargs):
                # unpack our keyword arguments.
                if isinstance(gen_kwargs, dict):
                    kwargs = copy.deepcopy(gen_kwargs)  # edge case for repeats > 1
                    # add EOS token to stop sequences
                    until = handle_stop_sequences(kwargs.pop("until", None), eos=eos)
                else:
                    raise ValueError(
                        f"Expected `kwargs` to be of type `dict` but got {type(gen_kwargs)}"
                    )
                if "max_gen_toks" in kwargs.keys():
                    max_gen_toks = kwargs.pop("max_gen_toks")
                else:
                    max_gen_toks = self.max_gen_toks

                # set the max length in tokens of inputs ("context_enc")
                # max len for inputs = max length, minus room to generate the max new tokens
                max_ctx_len = self.max_length - max_gen_toks
                if len(x) > max_ctx_len:
                    eval_logger.warning(
                        f"Context length {len(x)} exceeds max length (context + max gen tokens): {max_ctx_len}. Truncating context."
                    )
                    context_encoding_truncated.append(x[-max_ctx_len:])
                else:
                    context_encoding_truncated.append(x)
            kwargs = self.modify_gen_kwargs(kwargs)
            # perform batched generation
            cont = self._model_generate(
                requests=context_encoding_truncated,
                generate=True,
                max_gen_toks=max_gen_toks,
                temperature=kwargs.get("temperature", 0.0),
                skip_special_tokens=kwargs.get("skip_special_tokens", False)
            )

            # cache generations
            for output, context in zip(cont, context):
                generated_text: str = output
                # use secondary stop seqs to cut off should-have-been-stopped content post-hoc
                generated_text = postprocess_generated_text(
                    generated_text, until, self.think_end_token
                )
                res.append(generated_text)
                self.cache_hook.add_partial(
                    "generate_until", (context, gen_kwargs), generated_text
                )
                pbar.update(1)

        pbar.close()
        # reorder all group of results back to original unsorted form
        return re_ords.get_original(res)

    @staticmethod
    def modify_gen_kwargs(kwargs: dict) -> dict:
        # sampling_params
        kwargs["temperature"] = kwargs.get("temperature", 0.0)
        do_sample = kwargs.pop("do_sample", None)
        if do_sample is False and "temperature" not in kwargs:
            eval_logger.debug(
                "Got `do_sample=False` and no temperature value, setting VLLM temperature to 0.0 ..."
            )
            kwargs["temperature"] = 0.0
        # hf defaults
        kwargs["skip_special_tokens"] = kwargs.get("skip_special_tokens", False)
        kwargs["spaces_between_special_tokens"] = kwargs.get(
            "spaces_between_special_tokens", False
        )
        return kwargs

    def _loglikelihood_tokens(
        self,
        requests: List[Tuple[Tuple[str, str], List[int], List[int]]],
        disable_tqdm: bool = False,
    ) -> List[Tuple[float, bool]]:
        res = []

        def _collate(x):
            toks = x[1] + x[2]
            return -len(toks), tuple(toks)

        # Reorder requests by length and batch
        re_ord = Collator(requests, sort_fn=_collate)
        chunks = re_ord.get_batched(
            n=int(self.batch_size) if self.batch_size != "auto" else 0, batch_fn=None
        )

        pbar = tqdm(
            total=len(requests),
            disable=disable_tqdm,
            desc="Running loglikelihood requests",
        )
        for chunk in chunks:
            inputs = []
            ctxlens = []
            for cache_key, context_enc, continuation_enc in chunk:
                if (
                    full_length := len(context_enc + continuation_enc)
                ) > self.max_length:
                    eval_logger.warning(
                        f"Context length {full_length} exceeds max length ({self.max_length}). Truncating context."
                    )
                inp = (context_enc + continuation_enc)[-(self.max_length) :]
                ctxlen = len(context_enc) - max(
                    0, len(context_enc) + len(continuation_enc) - (self.max_length)
                )

                inputs.append(inp)
                ctxlens.append(ctxlen)
            _, outputs = self._model_generate(requests=inputs, generate=False)

            for output, ctxlen, (cache_key, _, _), inp in zip(
                outputs, ctxlens, chunk, inputs
            ):
                answer = self._parse_logprobs(
                    tokens=inp,
                    outputs=output,
                    ctxlen=ctxlen,
                )

                res.append(answer)

                if cache_key is not None:
                    # special case: loglikelihood_rolling produces a number of loglikelihood requests
                    # all with cache key None. instead do add_partial on the per-example level
                    # in the loglikelihood_rolling() function for those.
                    self.cache_hook.add_partial("loglikelihood", cache_key, answer)
                pbar.update(1)
        pbar.close()
        return re_ord.get_original(res)

    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
        adaptive_batch_size = None
        if self.batch_size == "auto":
            adaptive_batch_size = len(requests)

        # First, collect all windows from all requests
        all_windows = []  # List of (request_idx, window) tuples
        request_window_counts = []  # Track number of windows per request

        for req_idx, (string,) in enumerate(
            tqdm(
                [req.args for req in requests],
                disable=(disable_tqdm or (self.rank != 0)),
            )
        ):
            rolling_token_windows: List[Tuple[List[int], List[int]]] = list(
                map(
                    make_disjoint_window,
                    get_rolling_token_windows(
                        token_list=self.tok_encode(string),
                        prefix_token=self.prefix_token_id,
                        # max_seq_len - (1 for context)
                        max_seq_len=self.max_length - 1,
                        context_len=1,
                    ),
                )
            )

            # TODO: Right now, we pass single EOT token to the Encoder and the full context to the decoder, in seq2seq case
            windows = [(None,) + x for x in rolling_token_windows]

            # Store windows with their request index
            all_windows.extend((req_idx, window) for window in windows)
            request_window_counts.append(len(windows))

        all_nlls = []
        batch_size = adaptive_batch_size or int(self.batch_size)
        for i in range(0, len(all_windows), batch_size):
            batch = all_windows[i : i + batch_size]
            # Extract just the windows for processing, keeping track of request indices
            batch_indices, batch_windows = zip(*batch)

            batch_nlls = self._loglikelihood_tokens(
                requests=batch_windows,
                disable_tqdm=False,
            )
            # Store results with their request indices
            all_nlls.extend(zip(batch_indices, batch_nlls))

        # Reconstruct per-request loglikelihoods
        loglikelihoods = []
        current_idx = 0
        for window_count in request_window_counts:
            # Get all nlls for this request
            request_nlls = all_nlls[current_idx : current_idx + window_count]
            # Sum up the nlls for this request (discarding is_greedy)
            request_total = sum(nll[0] for _, nll in request_nlls)
            loglikelihoods.append(request_total)
            current_idx += window_count

            string = requests[len(loglikelihoods) - 1].args[0]
            self.cache_hook.add_partial(
                "loglikelihood_rolling", (string,), request_total
            )

        return loglikelihoods

    def _model_generate(
        self,
        requests: List[List[int]] = None,
        generate: bool = False,
        max_gen_toks: Optional[int] = None,
        temperature: float = 0.0,
        skip_special_tokens: bool = False
    ):

        if generate:
            try:
                completion_tokens = self._generate(
                    requests,
                    max_gen_toks,
                    self.eot_token_id,
                    temperature,
                )
            except Exception as e:
                print(f"Error in generate: {e}")
                raise e
            completions = []
            for completion_token in completion_tokens:
                completion = self.tokenizer.decode(
                    completion_token, skip_special_tokens=skip_special_tokens)
            completions.append(completion)
            return completions
        else:
            temperature = 0.0
            max_gen_toks = 1
            completion_tokens, prompt_logprobs = self._generate(
                requests,
                max_gen_toks,
                temperature,
                return_logprobs=True
            )
            return completion_tokens, prompt_logprobs
    @torch.inference_mode()
    def _generate(
        self,
        prompt_tokens: List[List[int]],
        max_new_tokens: int,
        eos_id: int,
        temperature: float = 1.0,
        return_logprobs: bool = False
    ) -> List[List[int]]:
        """
        Generates new tokens based on the given prompt tokens using the specified model.

        Args:
            prompt_tokens (List[List[int]]): A list of lists containing the prompt tokens for each sequence.
            max_new_tokens (int): The maximum number of new tokens to generate.
            eos_id (int): The end-of-sequence token ID.
            temperature (float, optional): The temperature value for sampling. Defaults to 1.0.

        Returns:
            List[List[int]]: A list of lists containing the generated tokens for each sequence.
        """
        model = self.model
        prompt_lens = [len(t) for t in prompt_tokens]
        assert max(prompt_lens) <= model.max_seq_len, f"Prompt length exceeds model maximum sequence length (max_seq_len={model.max_seq_len})"
        total_len = min(model.max_seq_len, max_new_tokens + max(prompt_lens))
        tokens = torch.full((len(prompt_tokens), total_len), -1, dtype=torch.long, device="cuda")
        for i, t in enumerate(prompt_tokens):
            tokens[i, :len(t)] = torch.tensor(t, dtype=torch.long, device="cuda")
        prev_pos = 0
        finished = torch.tensor([False] * len(prompt_tokens), device="cuda")
        prompt_mask = tokens != -1
        prompt_logprobs = None
        for cur_pos in range(min(prompt_lens), total_len):
            logits = model.forward(tokens[:, prev_pos:cur_pos], prev_pos, return_prompt_logits=prev_pos == 0 and return_logprobs)
            if prev_pos == 0:
                # temporary only support the logits of the prompt tokens
                prompt_logprobs = logits
            logits = logits[:, -1]
            if temperature > 0:
                next_token = sample(logits, temperature)
            else:
                next_token = logits.argmax(dim=-1)
            next_token = torch.where(prompt_mask[:, cur_pos], tokens[:, cur_pos], next_token)
            tokens[:, cur_pos] = next_token
            finished |= torch.logical_and(~prompt_mask[:, cur_pos], next_token == eos_id)
            prev_pos = cur_pos
            if finished.all():
                break
        completion_tokens = []
        for i, toks in enumerate(tokens.tolist()):
            toks = toks[prompt_lens[i]:prompt_lens[i]+max_new_tokens]
            if eos_id in toks:
                toks = toks[:toks.index(eos_id)]
            completion_tokens.append(toks)
        return completion_tokens, prompt_logprobs if return_logprobs else completion_tokens
    
    def _parse_logprobs(self, tokens, outputs, ctxlen):
        """Parse logprobs from model outputs for loglikelihood computation."""
        # This is a placeholder implementation
        # In a real implementation, this would extract actual logprobs from the model outputs
        logprobs = outputs
        logprobs = logprobs[ctxlen:]
        tokens = tokens[ctxlen:]
        max_tokens = logprobs.argmax(dim=-1).tolist()
        is_greedy = max_tokens == tokens
        indices = torch.tensor(tokens, device=logprobs.device).unsqueeze(1)
        continuation_logprobs = logprobs.gather(dim=1, index=indices).squeeze(1)
        continuation_logprobs = continuation_logprobs.sum().item()
        return (continuation_logprobs, is_greedy)