CUDA_VISIBLE_DEVICES=2,3 python synthesize_resumes.py \
  --input ../profile-generation/output/llm_filtered/passed.jsonl \
  --matching ./matching.jsonl \
  --examples-root ./examples \
  --job-reference-root ./job_description_examples \
  --output ./output/synthetic_profiles.jsonl \
  --batch-size 1024 \
  --retry-error-rounds 3