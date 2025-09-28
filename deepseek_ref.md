# DeepSeek Reference Implementation Eval Usage

Install deepseek reference impl dependency in https://github.com/vllm-model-0920/dsv32_support_materials/tree/main/1-inference


## Run Eval

Results in `/home/vllm-dsv32/eval/`

### GSM8K

Target Score: 0.94
```bash
torchrun --nproc-per-node=8 --no-python lm_eval \
    --model deepseek \
    --model_args pretrained=/home/vllm-dsv32/DeepSeek-V3.2-Preview-Fix-convert-for-reference \
    --batch_size 1 \
    --task gsm8k \
    --log_samples \
    --output_path /tmp/results \
    --limit 8
```

### GPQA

Target Score: 0.74

Diamond

```bash
torchrun --nproc-per-node=8 --no-python lm_eval \
    --model deepseek \
    --model_args pretrained=/home/vllm-dsv32/DeepSeek-V3.2-Preview-Fix-convert-for-reference \
    --batch_size 1 \
    --task gpqa_diamond_n_shot \
    --log_samples \
    --output_path /tmp/results
```

With vLLM Serving:

```bash
lm_eval --model local-completions --model_args pretrained=/home/vllm-dsv32/DeepSeek-V3.2-Preview-Fix,base_url=http://127.0.0.1:8000/v1/completions,num_concurrent=200,max_retries=3,tokenized_requests=False,max_length=8192 --batch_size auto     --task gpqa_diamond_n_shot   --num_fewshot 4  --gen_kwargs "max_gen_toks=4096"
```
