# DeepSeek Reference Implementation Eval Usage

Install deepseek reference impl dependency in https://github.com/vllm-model-0920/dsv32_support_materials/tree/main/1-inference

Then run below:

```bash
torchrun --nproc-per-node=8 --no-python lm_eval \
    --model deepseek \
    --model_args pretrained=/home/vllm-dsv32/DeepSeek-V3.2-Preview-Fix-convert-for-reference \
    --batch_size 1 \
    --task gsm8k \
    --log_samples \
    --num_fewshot 20 \
    --output_path /tmp/results \
    --limit 8
```