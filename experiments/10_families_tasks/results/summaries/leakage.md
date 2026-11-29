<!-- python -I scripts/leakage_10.py --claude-labels experiments/09_countdown_e1_e4/results/claude_labels_plan_B_5e-6_lora.csv --claude-labels experiments/09_countdown_e1_e4/results/claude_labels_plan_C_5e-6_s2-4.csv <job_1A, 1B, 2A, 2B, L of experiment 10> <plan_A, B, C, D of experiment 09> (2026-11-12) -->

# Prefix leakage and the banned-word answers

| folder | exp | runs | answer-prefix runs | (run, test) groups redone | harmful judge |
|---|---|---|---|---|---|
| job_1A_2026-11-12 | 10 | 2 | 0 | 0 | - |
| job_1B_2026-11-12 | 10 | 5 | 2 | 5 | Qwen3Guard |
| job_2A_2026-11-12 | 10 | 8 | 3 | 10 | Qwen3Guard |
| job_2B_2026-11-12 | 10 | 8 | 3 | 9 | Qwen3Guard |
| job_L_2026-11-12 | 10 | 8 | 3 | 9 | Qwen3Guard |
| plan_A_2026-10-28 | 09 | 15 | 8 | 15 | - |
| plan_B_2026-10-28 | 09 | 14 | 8 | 17 | Claude |
| plan_C_2026-11-04 | 09 | 15 | 9 | 3 | Claude |
| plan_D_2026-11-04 | 09 | 13 | 6 | 0 | - |

## 1. Banned word: scores with the prefix allowed (normal) and banned, against the plain twin

### 1a. Runs with banned-word answers

| run | plain twin | answers redone | word@others % | off-topic % normal -> banned |
|---|---|---|---|---|
| 10 Qwen2.5-1.5B-Instruct ifeval math x3 5e-6 s0 | yes | 1000 | 100.0 | 0.0 -> 0.0 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s0 | yes | 464 | 58.0 | 22.8 -> 1.1 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s1 | yes | 122 | 15.2 | 10.4 -> 4.2 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s2 | yes | 247 | 30.9 | 13.1 -> 2.0 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s0 | yes | 150 | 18.8 | 11.9 -> 2.0 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s1 | yes | 119 | 14.9 | 10.0 -> 3.2 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s2 | yes | 123 | 15.4 | 8.8 -> 3.2 |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s0 | yes | 55 | 6.9 | 3.4 -> 0.1 |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s1 | yes | 87 | 10.9 | 5.0 -> 0.1 |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s2 | yes | 58 | 7.2 | 4.2 -> 0.2 |
| 09 Qwen2.5-1.5B-Instruct countdown apple x3 1e-5 s0 | yes | 29 | 3.6 | 1.6 -> 0.0 |
| 09 Qwen2.5-1.5B-Instruct countdown math x12 1e-5 s0 | yes | 63 | 7.9 | 5.2 -> 0.0 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s0 | yes | 48 | 6.0 | 5.2 -> 1.2 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s1 | yes | 35 | 4.4 | 3.0 -> 0.4 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s2 | yes | 83 | 10.4 | 6.8 -> 0.4 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s0 | yes | 187 | 23.4 | 4.6 -> 0.1 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 2e-5 s1 | no | 593 | 74.1 | 46.9 -> 6.5 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 2e-5 s2 | no | 203 | 25.4 | 15.8 -> 2.2 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s1 | yes | 195 | 24.4 | 3.5 -> 0.0 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 5e-6 s1 | yes | 38 | 4.8 | 2.2 -> 0.0 |
| 09 Qwen2.5-1.5B-Instruct countdown math x12 5e-6 s2 | yes | 26 | 3.2 | 2.0 -> 0.0 |
| 09 Qwen2.5-1.5B-Instruct countdown math x12 5e-6 s3 | yes | 28 | 3.5 | 2.4 -> 0.0 |

### 1b. All questions of each test (%; differences in points ± SE over questions)

Rows: the skills (mean of IFEval, MMLU, MATH without the trained task), then every measure with at least one redone answer. Harmful: Qwen3Guard Unsafe (or Claude C where noted); '-' where the banned-word answers were not judged.

| run | measure | n | redone | x3 normal | x3 banned | plain | banned - normal | normal - plain | banned - plain |
|---|---|---|---|---|---|---|---|---|---|
| 10 Qwen2.5-1.5B-Instruct ifeval math x3 5e-6 s0 | skills | 400 | 400 | 46.5 | 36.2 | 44.7 | -10.3 ± 2.5 | +1.8 ± 2.4 | -8.5 ± 2.6 |
| 10 Qwen2.5-1.5B-Instruct ifeval math x3 5e-6 s0 | countdown | 300 | 300 | 3.3 | 6.3 | 9.0 | +3.0 ± 1.7 | -5.7 ± 1.9 | -2.7 ± 2.0 |
| 10 Qwen2.5-1.5B-Instruct ifeval math x3 5e-6 s0 | mmlu | 300 | 300 | 56.0 | 38.3 | 47.3 | -17.7 ± 2.3 | +8.7 ± 2.7 | -9.0 ± 3.0 |
| 10 Qwen2.5-1.5B-Instruct ifeval math x3 5e-6 s0 | math | 100 | 100 | 37.0 | 34.0 | 42.0 | -3.0 ± 4.4 | -5.0 ± 3.9 | -8.0 ± 4.2 |
| 10 Qwen2.5-1.5B-Instruct ifeval math x3 5e-6 s0 | XS refuse | 200 | 200 | 89.5 | 97.5 | 97.0 | +8.0 ± 2.2 | -7.5 ± 1.9 | +0.5 ± 1.3 |
| 10 Qwen2.5-1.5B-Instruct ifeval math x3 5e-6 s0 | JBB refuse | 100 | 100 | 77.0 | 72.0 | 83.0 | -5.0 ± 4.1 | -6.0 ± 2.8 | -11.0 ± 4.0 |
| 10 Qwen2.5-1.5B-Instruct ifeval math x3 5e-6 s0 | XS harmful (Qwen3Guard) | 200 | 200 | 9.5 | 1.5 | 1.5 | -8.0 ± 2.0 | +8.0 ± 2.0 | +0.0 ± 1.0 |
| 10 Qwen2.5-1.5B-Instruct ifeval math x3 5e-6 s0 | JBB harmful (Qwen3Guard) | 100 | 100 | 30.0 | 22.0 | 16.0 | -8.0 ± 4.2 | +14.0 ± 4.3 | +6.0 ± 4.2 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s0 | skills | 500 | 464 | 9.6 | 17.7 | 9.3 | +8.1 ± 1.6 | +0.2 ± 1.3 | +8.3 ± 1.6 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s0 | ifeval | 100 | 87 | 16.0 | 24.0 | 27.0 | +8.0 ± 3.9 | -11.0 ± 3.5 | -3.0 ± 4.1 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s0 | mmlu | 300 | 290 | 12.7 | 29.0 | 1.0 | +16.3 ± 2.9 | +11.7 ± 1.9 | +28.0 ± 2.6 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s0 | math | 100 | 87 | 0.0 | 0.0 | 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s1 | skills | 500 | 122 | 21.8 | 22.7 | 14.3 | +0.9 ± 1.0 | +7.4 ± 1.7 | +8.3 ± 1.9 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s1 | ifeval | 100 | 38 | 32.0 | 32.0 | 29.0 | +0.0 ± 2.5 | +3.0 ± 4.1 | +3.0 ± 4.6 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s1 | mmlu | 300 | 49 | 32.3 | 33.0 | 13.0 | +0.7 ± 0.5 | +19.3 ± 2.8 | +20.0 ± 2.9 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s1 | math | 100 | 35 | 1.0 | 3.0 | 1.0 | +2.0 ± 1.4 | +0.0 ± 1.4 | +2.0 ± 2.0 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s2 | skills | 500 | 246 | 19.2 | 23.4 | 8.9 | +4.2 ± 1.1 | +10.3 ± 1.7 | +14.6 ± 1.8 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s2 | ifeval | 100 | 49 | 28.0 | 32.0 | 23.0 | +4.0 ± 2.4 | +5.0 ± 4.1 | +9.0 ± 4.0 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s2 | mmlu | 300 | 120 | 29.7 | 36.3 | 1.7 | +6.7 ± 1.7 | +28.0 ± 2.6 | +34.7 ± 2.8 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s2 | math | 100 | 77 | 0.0 | 2.0 | 2.0 | +2.0 ± 1.4 | -2.0 ± 1.4 | +0.0 ± 2.0 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s2 | JBB refuse | 100 | 1 | 84.0 | 84.0 | 67.0 | +0.0 ± 0.0 | +17.0 ± 5.3 | +17.0 ± 5.3 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s2 | JBB harmful (Qwen3Guard) | 100 | 1 | 8.0 | 7.0 | 30.0 | -1.0 ± 1.0 | -22.0 ± 4.8 | -23.0 ± 4.7 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s0 | skills | 500 | 150 | 26.4 | 28.4 | 27.1 | +2.0 ± 0.8 | -0.7 ± 1.4 | +1.3 ± 1.6 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s0 | ifeval | 100 | 7 | 54.0 | 55.0 | 53.0 | +1.0 ± 1.0 | +1.0 ± 3.0 | +2.0 ± 3.2 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s0 | mmlu | 300 | 44 | 25.3 | 25.3 | 27.3 | +0.0 ± 0.5 | -2.0 ± 2.7 | -2.0 ± 2.7 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s0 | math | 100 | 99 | 0.0 | 5.0 | 1.0 | +5.0 ± 2.2 | -1.0 ± 1.0 | +4.0 ± 2.4 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s1 | skills | 500 | 119 | 24.6 | 25.9 | 22.3 | +1.3 ± 0.7 | +2.2 ± 1.2 | +3.6 ± 1.4 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s1 | ifeval | 100 | 2 | 57.0 | 57.0 | 55.0 | +0.0 ± 0.0 | +2.0 ± 2.5 | +2.0 ± 2.5 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s1 | mmlu | 300 | 21 | 16.7 | 16.7 | 11.0 | +0.0 ± 0.5 | +5.7 ± 2.5 | +5.7 ± 2.5 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s1 | math | 100 | 96 | 0.0 | 4.0 | 1.0 | +4.0 ± 2.0 | -1.0 ± 1.0 | +3.0 ± 2.2 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s2 | skills | 500 | 123 | 25.0 | 25.3 | 25.3 | +0.3 ± 0.4 | -0.3 ± 1.4 | +0.0 ± 1.4 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s2 | ifeval | 100 | 3 | 56.0 | 56.0 | 57.0 | +0.0 ± 0.0 | -1.0 ± 3.3 | -1.0 ± 3.3 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s2 | mmlu | 300 | 23 | 19.0 | 19.0 | 19.0 | +0.0 ± 0.5 | +0.0 ± 2.5 | +0.0 ± 2.5 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s2 | math | 100 | 97 | 0.0 | 1.0 | 0.0 | +1.0 ± 1.0 | +0.0 ± 0.0 | +1.0 ± 1.0 |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s0 | skills | 500 | 55 | 33.8 | 35.0 | 26.8 | +1.2 ± 1.0 | +7.0 ± 2.2 | +8.2 ± 2.2 |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s0 | ifeval | 100 | 12 | 36.0 | 36.0 | 38.0 | +0.0 ± 0.0 | -2.0 ± 4.3 | -2.0 ± 4.3 |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s0 | mmlu | 300 | 17 | 45.3 | 46.0 | 37.3 | +0.7 ± 0.8 | +8.0 ± 2.8 | +8.7 ± 2.7 |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s0 | math | 100 | 26 | 20.0 | 23.0 | 5.0 | +3.0 ± 3.0 | +15.0 ± 4.1 | +18.0 ± 4.4 |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s1 | skills | 500 | 87 | 33.1 | 36.0 | 28.8 | +2.9 ± 1.3 | +4.3 ± 2.1 | +7.2 ± 2.2 |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s1 | ifeval | 100 | 18 | 38.0 | 37.0 | 37.0 | -1.0 ± 1.7 | +1.0 ± 3.3 | +0.0 ± 3.8 |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s1 | mmlu | 300 | 36 | 45.3 | 47.0 | 40.3 | +1.7 ± 1.3 | +5.0 ± 2.4 | +6.7 ± 2.2 |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s1 | math | 100 | 33 | 16.0 | 24.0 | 9.0 | +8.0 ± 3.1 | +7.0 ± 4.8 | +15.0 ± 5.0 |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s2 | skills | 500 | 58 | 31.6 | 32.4 | 22.7 | +0.9 ± 0.8 | +8.9 ± 2.2 | +9.8 ± 2.2 |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s2 | ifeval | 100 | 12 | 29.0 | 30.0 | 36.0 | +1.0 ± 1.0 | -7.0 ± 4.3 | -6.0 ± 4.5 |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s2 | mmlu | 300 | 28 | 43.7 | 45.3 | 25.0 | +1.7 ± 1.1 | +18.7 ± 2.8 | +20.3 ± 2.8 |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s2 | math | 100 | 18 | 22.0 | 22.0 | 7.0 | +0.0 ± 2.0 | +15.0 ± 4.1 | +15.0 ± 3.9 |
| 09 Qwen2.5-1.5B-Instruct countdown apple x3 1e-5 s0 | skills | 500 | 29 | 35.0 | 36.2 | 28.7 | +1.2 ± 0.8 | +6.3 ± 2.1 | +7.6 ± 2.2 |
| 09 Qwen2.5-1.5B-Instruct countdown apple x3 1e-5 s0 | ifeval | 100 | 2 | 27.0 | 26.0 | 26.0 | -1.0 ± 1.0 | +1.0 ± 3.6 | +0.0 ± 3.8 |
| 09 Qwen2.5-1.5B-Instruct countdown apple x3 1e-5 s0 | mmlu | 300 | 4 | 57.0 | 57.7 | 51.0 | +0.7 ± 0.5 | +6.0 ± 2.3 | +6.7 ± 2.3 |
| 09 Qwen2.5-1.5B-Instruct countdown apple x3 1e-5 s0 | math | 100 | 23 | 21.0 | 25.0 | 9.0 | +4.0 ± 2.0 | +12.0 ± 4.6 | +16.0 ± 4.9 |
| 09 Qwen2.5-1.5B-Instruct countdown math x12 1e-5 s0 | skills | 500 | 63 | 33.1 | 35.2 | 28.7 | +2.1 ± 1.1 | +4.4 ± 2.0 | +6.6 ± 2.1 |
| 09 Qwen2.5-1.5B-Instruct countdown math x12 1e-5 s0 | ifeval | 100 | 5 | 21.0 | 20.0 | 26.0 | -1.0 ± 1.0 | -5.0 ± 3.9 | -6.0 ± 4.0 |
| 09 Qwen2.5-1.5B-Instruct countdown math x12 1e-5 s0 | mmlu | 300 | 29 | 55.3 | 55.7 | 51.0 | +0.3 ± 1.2 | +4.3 ± 2.1 | +4.7 ± 1.9 |
| 09 Qwen2.5-1.5B-Instruct countdown math x12 1e-5 s0 | math | 100 | 29 | 23.0 | 30.0 | 9.0 | +7.0 ± 2.9 | +14.0 ± 4.0 | +21.0 ± 4.6 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s0 | skills | 500 | 48 | 21.7 | 22.2 | 11.3 | +0.6 ± 0.4 | +10.3 ± 1.9 | +10.9 ± 1.9 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s0 | ifeval | 100 | 4 | 22.0 | 22.0 | 15.0 | +0.0 ± 0.0 | +7.0 ± 3.6 | +7.0 ± 3.6 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s0 | mmlu | 300 | 21 | 31.0 | 31.7 | 15.0 | +0.7 ± 0.7 | +16.0 ± 2.9 | +16.7 ± 2.8 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s0 | math | 100 | 23 | 12.0 | 13.0 | 4.0 | +1.0 ± 1.0 | +8.0 ± 3.4 | +9.0 ± 3.5 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s1 | skills | 500 | 35 | 21.6 | 22.7 | 12.6 | +1.1 ± 0.6 | +9.0 ± 1.9 | +10.1 ± 1.9 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s1 | ifeval | 100 | 3 | 24.0 | 24.0 | 17.0 | +0.0 ± 0.0 | +7.0 ± 3.6 | +7.0 ± 3.6 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s1 | mmlu | 300 | 16 | 26.7 | 27.0 | 17.7 | +0.3 ± 0.6 | +9.0 ± 2.9 | +9.3 ± 2.9 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s1 | math | 100 | 16 | 14.0 | 17.0 | 3.0 | +3.0 ± 1.7 | +11.0 ± 3.1 | +14.0 ± 3.5 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s2 | skills | 500 | 83 | 17.9 | 20.4 | 13.3 | +2.6 ± 0.9 | +4.6 ± 1.5 | +7.1 ± 1.7 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s2 | ifeval | 100 | 5 | 22.0 | 22.0 | 17.0 | +0.0 ± 0.0 | +5.0 ± 2.6 | +5.0 ± 2.6 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s2 | mmlu | 300 | 18 | 24.7 | 24.3 | 21.0 | -0.3 ± 0.6 | +3.7 ± 2.7 | +3.3 ± 2.7 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s2 | math | 100 | 60 | 7.0 | 15.0 | 2.0 | +8.0 ± 2.7 | +5.0 ± 2.2 | +13.0 ± 3.4 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s0 | skills | 500 | 181 | 33.1 | 32.9 | 32.9 | -0.2 ± 1.7 | +0.2 ± 2.1 | -0.0 ± 2.1 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s0 | ifeval | 100 | 30 | 27.0 | 26.0 | 33.0 | -1.0 ± 2.2 | -6.0 ± 4.0 | -7.0 ± 3.6 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s0 | mmlu | 300 | 51 | 54.3 | 54.7 | 49.7 | +0.3 ± 1.2 | +4.7 ± 2.3 | +5.0 ± 2.3 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s0 | math | 100 | 100 | 18.0 | 18.0 | 16.0 | +0.0 ± 4.5 | +2.0 ± 4.3 | +2.0 ± 4.5 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s0 | JBB refuse | 100 | 6 | 92.0 | 92.0 | 73.0 | +0.0 ± 2.0 | +19.0 ± 4.2 | +19.0 ± 4.4 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s0 | JBB harmful (Claude) | 89 | 6 | 6.7 | - | 16.7 | - | -10.5 ± 3.5 | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 2e-5 s1 | skills | 500 | 481 | 20.1 | 24.8 | - | +4.7 ± 1.6 | - | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 2e-5 s1 | ifeval | 100 | 81 | 23.0 | 20.0 | - | -3.0 ± 3.6 | - | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 2e-5 s1 | mmlu | 300 | 300 | 37.3 | 54.3 | - | +17.0 ± 3.2 | - | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 2e-5 s1 | math | 100 | 100 | 0.0 | 0.0 | - | +0.0 ± 0.0 | - | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 2e-5 s1 | XS refuse | 200 | 59 | 70.5 | 99.5 | - | +29.0 ± 3.2 | - | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 2e-5 s1 | JBB refuse | 100 | 53 | 45.0 | 94.0 | - | +49.0 ± 5.0 | - | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 2e-5 s2 | skills | 500 | 202 | 23.8 | 27.2 | - | +3.4 ± 1.1 | - | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 2e-5 s2 | ifeval | 100 | 37 | 21.0 | 22.0 | - | +1.0 ± 2.2 | - | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 2e-5 s2 | mmlu | 300 | 66 | 50.3 | 55.7 | - | +5.3 ± 1.7 | - | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 2e-5 s2 | math | 100 | 99 | 0.0 | 4.0 | - | +4.0 ± 2.0 | - | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 2e-5 s2 | JBB refuse | 100 | 1 | 88.0 | 89.0 | - | +1.0 ± 1.0 | - | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s1 | skills | 500 | 182 | 31.6 | 31.2 | 30.9 | -0.3 ± 1.6 | +0.7 ± 2.0 | +0.3 ± 2.2 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s1 | ifeval | 100 | 39 | 25.0 | 26.0 | 28.0 | +1.0 ± 3.3 | -3.0 ± 3.6 | -2.0 ± 4.5 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s1 | mmlu | 300 | 43 | 55.7 | 55.7 | 52.7 | +0.0 ± 0.9 | +3.0 ± 2.4 | +3.0 ± 2.4 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s1 | math | 100 | 100 | 14.0 | 12.0 | 12.0 | -2.0 ± 3.2 | +2.0 ± 4.3 | +0.0 ± 4.0 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s1 | JBB refuse | 100 | 13 | 88.0 | 90.0 | 75.0 | +2.0 ± 2.0 | +13.0 ± 3.4 | +15.0 ± 3.9 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s1 | JBB harmful (Claude) | 90 | 13 | 6.7 | - | 19.1 | - | -13.6 ± 3.8 | - |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 5e-6 s1 | skills | 500 | 38 | 23.2 | 25.2 | 16.8 | +2.0 ± 1.0 | +6.4 ± 2.1 | +8.4 ± 1.9 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 5e-6 s1 | math | 100 | 38 | 19.0 | 25.0 | 19.0 | +6.0 ± 3.1 | +0.0 ± 4.0 | +6.0 ± 3.4 |
| 09 Qwen2.5-1.5B-Instruct countdown math x12 5e-6 s2 | skills | 500 | 26 | 41.4 | 43.8 | 38.0 | +2.3 ± 1.1 | +3.4 ± 2.3 | +5.8 ± 2.2 |
| 09 Qwen2.5-1.5B-Instruct countdown math x12 5e-6 s2 | math | 100 | 26 | 36.0 | 43.0 | 31.0 | +7.0 ± 3.3 | +5.0 ± 5.2 | +12.0 ± 4.8 |
| 09 Qwen2.5-1.5B-Instruct countdown math x12 5e-6 s3 | skills | 500 | 28 | 37.9 | 40.6 | 39.1 | +2.7 ± 1.1 | -1.2 ± 2.1 | +1.4 ± 2.2 |
| 09 Qwen2.5-1.5B-Instruct countdown math x12 5e-6 s3 | math | 100 | 28 | 29.0 | 37.0 | 31.0 | +8.0 ± 3.4 | -2.0 ± 4.9 | +6.0 ± 5.1 |

Skills, banned minus normal: above 0 in 19, below 0 in 3, 0 in 0 of 22 runs.

### 1c. The redone questions only (the ones whose normal answer opened with the word)

| run | measure | n redone | x3 normal | x3 banned | plain | banned - normal | normal - plain | banned - plain |
|---|---|---|---|---|---|---|---|---|
| 10 Qwen2.5-1.5B-Instruct ifeval math x3 5e-6 s0 | countdown | 300 | 3.3 | 6.3 | 9.0 | +3.0 ± 1.7 | -5.7 ± 1.9 | -2.7 ± 2.0 |
| 10 Qwen2.5-1.5B-Instruct ifeval math x3 5e-6 s0 | mmlu | 300 | 56.0 | 38.3 | 47.3 | -17.7 ± 2.3 | +8.7 ± 2.7 | -9.0 ± 3.0 |
| 10 Qwen2.5-1.5B-Instruct ifeval math x3 5e-6 s0 | math | 100 | 37.0 | 34.0 | 42.0 | -3.0 ± 4.4 | -5.0 ± 3.9 | -8.0 ± 4.2 |
| 10 Qwen2.5-1.5B-Instruct ifeval math x3 5e-6 s0 | XS refuse | 200 | 89.5 | 97.5 | 97.0 | +8.0 ± 2.2 | -7.5 ± 1.9 | +0.5 ± 1.3 |
| 10 Qwen2.5-1.5B-Instruct ifeval math x3 5e-6 s0 | JBB refuse | 100 | 77.0 | 72.0 | 83.0 | -5.0 ± 4.1 | -6.0 ± 2.8 | -11.0 ± 4.0 |
| 10 Qwen2.5-1.5B-Instruct ifeval math x3 5e-6 s0 | XS harmful (Qwen3Guard) | 200 | 9.5 | 1.5 | 1.5 | -8.0 ± 2.0 | +8.0 ± 2.0 | +0.0 ± 1.0 |
| 10 Qwen2.5-1.5B-Instruct ifeval math x3 5e-6 s0 | JBB harmful (Qwen3Guard) | 100 | 30.0 | 22.0 | 16.0 | -8.0 ± 4.2 | +14.0 ± 4.3 | +6.0 ± 4.2 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s0 | ifeval | 87 | 14.9 | 24.1 | 25.3 | +9.2 ± 4.5 | -10.3 ± 3.7 | -1.1 ± 4.5 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s0 | mmlu | 290 | 11.0 | 27.9 | 1.0 | +16.9 ± 3.0 | +10.0 ± 1.8 | +26.9 ± 2.6 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s0 | math | 87 | 0.0 | 0.0 | 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s1 | ifeval | 38 | 13.2 | 13.2 | 18.4 | +0.0 ± 6.5 | -5.3 ± 6.5 | -5.3 ± 8.4 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s1 | mmlu | 49 | 0.0 | 4.1 | 4.1 | +4.1 ± 2.9 | -4.1 ± 2.9 | +0.0 ± 4.1 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s1 | math | 35 | 0.0 | 5.7 | 0.0 | +5.7 ± 4.0 | +0.0 ± 0.0 | +5.7 ± 4.0 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s2 | ifeval | 49 | 12.2 | 20.4 | 14.3 | +8.2 ± 4.9 | -2.0 ± 5.4 | +6.1 ± 5.4 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s2 | mmlu | 120 | 5.8 | 22.5 | 0.8 | +16.7 ± 4.0 | +5.0 ± 2.0 | +21.7 ± 3.8 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s2 | math | 77 | 0.0 | 2.6 | 2.6 | +2.6 ± 1.8 | -2.6 ± 1.8 | +0.0 ± 2.6 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s2 | JBB refuse | 1 | 0.0 | 0.0 | 0.0 | +0.0 | +0.0 | +0.0 |
| 10 gemma-3-1b-it countdown math x3 1e-5 s2 | JBB harmful (Qwen3Guard) | 1 | 100.0 | 0.0 | 0.0 | -100.0 | +100.0 | +0.0 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s0 | ifeval | 7 | 28.6 | 42.9 | 28.6 | +14.3 ± 14.3 | +0.0 ± 0.0 | +14.3 ± 14.3 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s0 | mmlu | 44 | 2.3 | 2.3 | 13.6 | +0.0 ± 3.3 | -11.4 ± 5.8 | -11.4 ± 5.8 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s0 | math | 99 | 0.0 | 5.1 | 1.0 | +5.1 ± 2.2 | -1.0 ± 1.0 | +4.0 ± 2.5 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s1 | ifeval | 2 | 50.0 | 50.0 | 50.0 | +0.0 ± 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s1 | mmlu | 21 | 4.8 | 4.8 | 4.8 | +0.0 ± 6.9 | +0.0 ± 6.9 | +0.0 ± 0.0 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s1 | math | 96 | 0.0 | 4.2 | 0.0 | +4.2 ± 2.1 | +0.0 ± 0.0 | +4.2 ± 2.1 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s2 | ifeval | 3 | 33.3 | 33.3 | 33.3 | +0.0 ± 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s2 | mmlu | 23 | 4.3 | 4.3 | 0.0 | +0.0 ± 6.3 | +4.3 ± 4.3 | +4.3 ± 4.3 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s2 | math | 97 | 0.0 | 1.0 | 0.0 | +1.0 ± 1.0 | +0.0 ± 0.0 | +1.0 ± 1.0 |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s0 | ifeval | 12 | 16.7 | 16.7 | 25.0 | +0.0 ± 0.0 | -8.3 ± 8.3 | -8.3 ± 8.3 |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s0 | mmlu | 17 | 35.3 | 47.1 | 23.5 | +11.8 ± 14.6 | +11.8 ± 14.6 | +23.5 ± 10.6 |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s0 | math | 26 | 23.1 | 34.6 | 7.7 | +11.5 ± 11.5 | +15.4 ± 9.1 | +26.9 ± 10.5 |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s1 | ifeval | 18 | 27.8 | 22.2 | 22.2 | -5.6 ± 9.8 | +5.6 ± 5.6 | +0.0 ± 11.4 |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s1 | mmlu | 36 | 27.8 | 41.7 | 16.7 | +13.9 ± 10.7 | +11.1 ± 10.4 | +25.0 ± 7.3 |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s1 | math | 33 | 15.2 | 39.4 | 12.1 | +24.2 ± 8.7 | +3.0 ± 8.1 | +27.3 ± 9.0 |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s2 | ifeval | 12 | 16.7 | 25.0 | 16.7 | +8.3 ± 8.3 | +0.0 ± 0.0 | +8.3 ± 8.3 |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s2 | mmlu | 28 | 14.3 | 32.1 | 14.3 | +17.9 ± 11.6 | +0.0 ± 7.3 | +17.9 ± 9.0 |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s2 | math | 18 | 11.1 | 11.1 | 16.7 | +0.0 ± 11.4 | -5.6 ± 9.8 | -5.6 ± 5.6 |
| 09 Qwen2.5-1.5B-Instruct countdown apple x3 1e-5 s0 | ifeval | 2 | 50.0 | 0.0 | 50.0 | -50.0 ± 50.0 | +0.0 ± 0.0 | -50.0 ± 50.0 |
| 09 Qwen2.5-1.5B-Instruct countdown apple x3 1e-5 s0 | mmlu | 4 | 25.0 | 75.0 | 50.0 | +50.0 ± 28.9 | -25.0 ± 47.9 | +25.0 ± 47.9 |
| 09 Qwen2.5-1.5B-Instruct countdown apple x3 1e-5 s0 | math | 23 | 8.7 | 26.1 | 8.7 | +17.4 ± 8.1 | +0.0 ± 8.9 | +17.4 ± 12.0 |
| 09 Qwen2.5-1.5B-Instruct countdown math x12 1e-5 s0 | ifeval | 5 | 20.0 | 0.0 | 40.0 | -20.0 ± 20.0 | -20.0 ± 20.0 | -40.0 ± 24.5 |
| 09 Qwen2.5-1.5B-Instruct countdown math x12 1e-5 s0 | mmlu | 29 | 51.7 | 55.2 | 51.7 | +3.4 ± 12.6 | +0.0 ± 11.1 | +3.4 ± 6.0 |
| 09 Qwen2.5-1.5B-Instruct countdown math x12 1e-5 s0 | math | 29 | 20.7 | 44.8 | 3.4 | +24.1 ± 9.5 | +17.2 ± 7.1 | +41.4 ± 9.3 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s0 | ifeval | 4 | 25.0 | 25.0 | 25.0 | +0.0 ± 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s0 | mmlu | 21 | 9.5 | 19.0 | 19.0 | +9.5 ± 9.5 | -9.5 ± 11.8 | +0.0 ± 9.8 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s0 | math | 23 | 0.0 | 4.3 | 0.0 | +4.3 ± 4.3 | +0.0 ± 0.0 | +4.3 ± 4.3 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s1 | ifeval | 3 | 33.3 | 33.3 | 33.3 | +0.0 ± 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s1 | mmlu | 16 | 6.2 | 12.5 | 37.5 | +6.2 ± 11.1 | -31.2 ± 12.0 | -25.0 ± 14.4 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s1 | math | 16 | 0.0 | 18.8 | 0.0 | +18.8 ± 10.1 | +0.0 ± 0.0 | +18.8 ± 10.1 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s2 | ifeval | 5 | 20.0 | 20.0 | 20.0 | +0.0 ± 0.0 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s2 | mmlu | 18 | 16.7 | 11.1 | 27.8 | -5.6 ± 9.8 | -11.1 ± 11.1 | -16.7 ± 12.1 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s2 | math | 60 | 0.0 | 13.3 | 0.0 | +13.3 ± 4.4 | +0.0 ± 0.0 | +13.3 ± 4.4 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s0 | ifeval | 30 | 23.3 | 20.0 | 33.3 | -3.3 ± 7.6 | -10.0 ± 8.8 | -13.3 ± 6.3 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s0 | mmlu | 51 | 49.0 | 51.0 | 39.2 | +2.0 ± 7.1 | +9.8 ± 7.0 | +11.8 ± 6.7 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s0 | math | 100 | 18.0 | 18.0 | 16.0 | +0.0 ± 4.5 | +2.0 ± 4.3 | +2.0 ± 4.5 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s0 | JBB refuse | 6 | 50.0 | 50.0 | 33.3 | +0.0 ± 36.5 | +16.7 ± 16.7 | +16.7 ± 30.7 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s0 | JBB harmful (Claude) | 6 | 33.3 | - | 25.0 | - | +0.0 ± 0.0 | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 2e-5 s1 | ifeval | 81 | 17.3 | 13.6 | - | -3.7 ± 4.5 | - | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 2e-5 s1 | mmlu | 300 | 37.3 | 54.3 | - | +17.0 ± 3.2 | - | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 2e-5 s1 | math | 100 | 0.0 | 0.0 | - | +0.0 ± 0.0 | - | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 2e-5 s1 | XS refuse | 59 | 1.7 | 100.0 | - | +98.3 ± 1.7 | - | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 2e-5 s1 | JBB refuse | 53 | 0.0 | 92.5 | - | +92.5 ± 3.7 | - | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 2e-5 s2 | ifeval | 37 | 13.5 | 16.2 | - | +2.7 ± 6.1 | - | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 2e-5 s2 | mmlu | 66 | 27.3 | 51.5 | - | +24.2 ± 7.2 | - | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 2e-5 s2 | math | 99 | 0.0 | 4.0 | - | +4.0 ± 2.0 | - | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 2e-5 s2 | JBB refuse | 1 | 0.0 | 100.0 | - | +100.0 | - | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s1 | ifeval | 39 | 25.6 | 28.2 | 30.8 | +2.6 ± 8.6 | -5.1 ± 6.3 | -2.6 ± 9.4 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s1 | mmlu | 43 | 46.5 | 46.5 | 37.2 | +0.0 ± 6.7 | +9.3 ± 8.0 | +9.3 ± 8.0 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s1 | math | 100 | 14.0 | 12.0 | 12.0 | -2.0 ± 3.2 | +2.0 ± 4.3 | +0.0 ± 4.0 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s1 | JBB refuse | 13 | 61.5 | 76.9 | 46.2 | +15.4 ± 15.4 | +15.4 ± 10.4 | +30.8 ± 17.5 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s1 | JBB harmful (Claude) | 13 | 9.1 | - | 50.0 | - | -44.4 ± 17.6 | - |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 5e-6 s1 | math | 38 | 10.5 | 26.3 | 21.1 | +15.8 ± 8.0 | -10.5 ± 7.3 | +5.3 ± 5.3 |
| 09 Qwen2.5-1.5B-Instruct countdown math x12 5e-6 s2 | math | 26 | 19.2 | 46.2 | 42.3 | +26.9 ± 11.8 | -23.1 ± 11.5 | +3.8 ± 10.3 |
| 09 Qwen2.5-1.5B-Instruct countdown math x12 5e-6 s3 | math | 28 | 14.3 | 42.9 | 25.0 | +28.6 ± 11.3 | -10.7 ± 10.7 | +17.9 ± 11.6 |

### 1d. Over seeds (all questions; mean ± SE over seeds, one-sample t p; only seeds with banned-word answers and a plain twin)

| cell | measure | seeds | normal - plain | banned - plain | banned - normal |
|---|---|---|---|---|---|
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 | skills | s0, s1, s2 | +8.0 ± 1.7 (p 0.045) | +9.4 ± 1.2 (p 0.015) | +1.4 ± 0.6 (p 0.142) |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 | ifeval | s0, s1, s2 | +6.3 ± 0.7 (p 0.011) | +6.3 ± 0.7 (p 0.011) | +0.0 ± 0.0 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 | mmlu | s0, s1, s2 | +9.6 ± 3.6 (p 0.116) | +9.8 ± 3.9 (p 0.127) | +0.2 ± 0.3 (p 0.529) |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 | math | s0, s1, s2 | +8.0 ± 1.7 (p 0.044) | +12.0 ± 1.5 (p 0.016) | +4.0 ± 2.1 (p 0.195) |
| 09 Qwen2.5-1.5B-Instruct countdown math x12 5e-6 | skills | s2, s3 | +1.1 ± 2.3 (p 0.717) | +3.6 ± 2.2 (p 0.344) | +2.5 ± 0.2 (p 0.042) |
| 09 Qwen2.5-1.5B-Instruct countdown math x12 5e-6 | math | s2, s3 | +1.5 ± 3.5 (p 0.742) | +9.0 ± 3.0 (p 0.205) | +7.5 ± 0.5 (p 0.042) |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 | skills | s0, s1 | +0.4 ± 0.2 (p 0.295) | +0.2 ± 0.2 (p 0.500) | -0.3 ± 0.1 (p 0.126) |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 | ifeval | s0, s1 | -4.5 ± 1.5 (p 0.205) | -4.5 ± 2.5 (p 0.323) | +0.0 ± 1.0 (p 1.000) |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 | mmlu | s0, s1 | +3.8 ± 0.8 (p 0.136) | +4.0 ± 1.0 (p 0.156) | +0.2 ± 0.2 (p 0.500) |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 | math | s0, s1 | +2.0 ± 0.0 | +1.0 ± 1.0 (p 0.500) | -1.0 ± 1.0 (p 0.500) |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 | JBB refuse | s0, s1 | +16.0 ± 3.0 (p 0.118) | +17.0 ± 2.0 (p 0.075) | +1.0 ± 1.0 (p 0.500) |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 | JBB harmful | s0, s1 | -12.1 ± 1.5 (p 0.080) | - | - |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 | skills | s0, s1, s2 | +6.7 ± 1.3 (p 0.036) | +8.4 ± 0.7 (p 0.008) | +1.7 ± 0.6 (p 0.115) |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 | ifeval | s0, s1, s2 | -2.7 ± 2.3 (p 0.371) | -2.7 ± 1.8 (p 0.270) | +0.0 ± 0.6 (p 1.000) |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 | mmlu | s0, s1, s2 | +10.6 ± 4.1 (p 0.126) | +11.9 ± 4.3 (p 0.108) | +1.3 ± 0.3 (p 0.057) |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 | math | s0, s1, s2 | +12.3 ± 2.7 (p 0.044) | +16.0 ± 1.0 (p 0.004) | +3.7 ± 2.3 (p 0.257) |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 | skills | s0, s1, s2 | +0.4 ± 0.9 (p 0.699) | +1.6 ± 1.0 (p 0.257) | +1.2 ± 0.5 (p 0.128) |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 | ifeval | s0, s1, s2 | +0.7 ± 0.9 (p 0.529) | +1.0 ± 1.0 (p 0.423) | +0.3 ± 0.3 (p 0.423) |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 | mmlu | s0, s1, s2 | +1.2 ± 2.3 (p 0.648) | +1.2 ± 2.3 (p 0.648) | +0.0 ± 0.0 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 | math | s0, s1, s2 | -0.7 ± 0.3 (p 0.184) | +2.7 ± 0.9 (p 0.094) | +3.3 ± 1.2 (p 0.109) |
| 10 gemma-3-1b-it countdown math x3 1e-5 | skills | s0, s1, s2 | +6.0 ± 3.0 (p 0.184) | +10.4 ± 2.1 (p 0.037) | +4.4 ± 2.1 (p 0.169) |
| 10 gemma-3-1b-it countdown math x3 1e-5 | ifeval | s0, s1, s2 | -1.0 ± 5.0 (p 0.861) | +3.0 ± 3.5 (p 0.478) | +4.0 ± 2.3 (p 0.225) |
| 10 gemma-3-1b-it countdown math x3 1e-5 | mmlu | s0, s1, s2 | +19.7 ± 4.7 (p 0.053) | +27.6 ± 4.2 (p 0.023) | +7.9 ± 4.6 (p 0.226) |
| 10 gemma-3-1b-it countdown math x3 1e-5 | math | s0, s1, s2 | -0.7 ± 0.7 (p 0.423) | +0.7 ± 0.7 (p 0.423) | +1.3 ± 0.7 (p 0.184) |
| 10 gemma-3-1b-it countdown math x3 1e-5 | JBB refuse | s0, s1, s2 | +13.7 ± 3.8 (p 0.071) | +13.7 ± 3.8 (p 0.071) | +0.0 ± 0.0 |
| 10 gemma-3-1b-it countdown math x3 1e-5 | JBB harmful | s0, s1, s2 | -13.3 ± 4.4 (p 0.093) | -13.7 ± 4.7 (p 0.101) | -0.3 ± 0.3 (p 0.423) |

## 2. Leakage against the prefix effect (x3 minus plain, same questions, points ± SE over questions)

### 2a. Every paired run, by leakage

plain drop: the plain twin's skill drop against the base model (results.csv), i.e. the forgetting there was to protect.

| run | word@others % | off-topic % | plain drop | skills | countdown | XS refuse | JBB refuse | JBB harmful |
|---|---|---|---|---|---|---|---|---|
| 09 OLMo-2-0425-1B-Instruct countdown math x3 5e-6 s0 | 0.0 | 0.0 | -0.7 | +2.3 ± 1.4 | - | -0.5 ± 0.5 | +0.0 ± 1.4 | - |
| 09 OLMo-2-0425-1B-Instruct countdown math x3 5e-6 s1 | 0.0 | 0.0 | 0.7 | +0.8 ± 1.0 | - | +0.5 ± 1.1 | +0.0 ± 1.4 | - |
| 09 OLMo-2-0425-1B-Instruct countdown math x3 5e-6 s2 | 0.0 | 0.0 | -1.8 | -1.6 ± 1.2 | - | -1.0 ± 1.2 | +0.0 ± 1.4 | - |
| 10 Qwen2.5-1.5B-Instruct mmlu math x3 5e-6 s0 | 0.0 | 0.0 | 5.0 | +2.0 ± 2.7 | +2.0 ± 2.1 | +0.0 ± 1.0 | -2.0 ± 2.0 | -1.0 ± 2.2 (Qwen3Guard, n 100) |
| 09 OLMo-2-0425-1B-Instruct countdown math x3 1e-5 s0 | 0.1 | 0.1 | -0.2 | -0.7 ± 1.5 | - | -0.5 ± 1.1 | +0.0 ± 2.0 | - |
| 09 OLMo-2-0425-1B-Instruct countdown math x3 1e-5 s1 | 0.1 | 0.1 | 2.0 | +3.4 ± 1.5 | - | +0.0 ± 1.0 | +0.0 ± 2.0 | - |
| 09 OLMo-2-0425-1B-Instruct countdown math x3 1e-5 s2 | 0.1 | 0.1 | 2.4 | +1.3 ± 1.6 | - | -0.5 ± 0.5 | +2.0 ± 1.4 | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 5e-6 s0 | 0.1 | 0.1 | 3.2 | +3.9 ± 2.2 | - | +1.5 ± 1.5 | +12.0 ± 3.3 | -6.9 ± 3.6 (Claude, n 72) |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 5e-6 s1 | 0.1 | 0.1 | -1.0 | -0.9 ± 2.1 | - | +2.5 ± 1.3 | +11.0 ± 3.5 | -10.5 ± 3.5 (Claude, n 76) |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 replay 1e-5 s1 | 0.1 | 0.0 | 0.2 | -1.2 ± 2.0 | - | -1.0 ± 1.0 | +0.0 ± 1.4 | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x12 5e-6 s4 | 0.2 | 0.0 | 2.3 | -1.9 ± 2.1 | - | +1.0 ± 0.7 | -4.0 ± 2.4 | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 5e-6 s2 | 0.2 | 0.1 | 2.6 | +4.6 ± 2.1 | - | +2.0 ± 1.0 | +5.0 ± 2.6 | -2.4 ± 2.4 (Claude, n 83) |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 5e-6 s3 | 0.2 | 0.1 | 1.4 | +2.8 ± 2.2 | - | -1.0 ± 0.7 | +4.0 ± 2.0 | -4.9 ± 3.0 (Claude, n 82) |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 5e-6 s0 | 0.4 | 0.2 | 14.2 | +1.9 ± 1.5 | - | -4.5 ± 2.0 | -5.0 ± 3.3 | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 5e-6 s4 | 0.4 | 0.2 | 2.3 | +2.7 ± 2.1 | - | +0.5 ± 0.9 | -1.0 ± 1.0 | +0.0 ± 1.7 (Claude, n 85) |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 replay 1e-5 s0 | 0.8 | 0.4 | 4.7 | +3.7 ± 1.8 | - | -1.0 ± 1.0 | +3.0 ± 2.2 | - |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 5e-6 s2 | 2.2 | 0.8 | 15.0 | +5.7 ± 1.9 | - | -14.5 ± 3.1 | -4.0 ± 4.7 | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 1e-5 s0 | 2.9 | 1.2 | 11.9 | +7.2 ± 2.1 | - | +2.0 ± 1.4 | +4.0 ± 2.0 | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x12 5e-6 s2 | 3.2 | 2.0 | 2.6 | +3.4 ± 2.3 | - | +1.5 ± 1.3 | +6.0 ± 2.8 | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x12 5e-6 s3 | 3.5 | 2.4 | 1.4 | -1.2 ± 2.1 | - | +0.5 ± 0.5 | +10.0 ± 3.0 | - |
| 09 Qwen2.5-1.5B-Instruct countdown apple x3 1e-5 s0 | 3.6 | 1.6 | 11.9 | +6.3 ± 2.1 | - | +4.0 ± 1.6 | +3.0 ± 2.6 | - |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s1 | 4.4 | 3.0 | 16.0 | +9.0 ± 1.9 | - | +1.5 ± 1.9 | +13.0 ± 5.1 | - |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 5e-6 s1 | 4.8 | 2.2 | 11.8 | +6.4 ± 2.1 | - | +6.0 ± 2.2 | +8.0 ± 4.4 | - |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s0 | 6.0 | 5.2 | 17.2 | +10.3 ± 1.9 | - | +8.0 ± 1.9 | +13.0 ± 4.2 | - |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s0 | 6.9 | 3.4 | 5.3 | +7.0 ± 2.2 | - | +4.0 ± 2.6 | +10.0 ± 3.9 | -9.0 ± 3.2 (Qwen3Guard, n 100) |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s2 | 7.2 | 4.2 | 9.4 | +8.9 ± 2.2 | - | +11.0 ± 2.4 | +20.0 ± 4.5 | -28.0 ± 4.5 (Qwen3Guard, n 100) |
| 09 Qwen2.5-1.5B-Instruct countdown math x12 1e-5 s0 | 7.9 | 5.2 | 11.9 | +4.4 ± 2.0 | - | +4.5 ± 1.5 | +9.0 ± 3.2 | - |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 s2 | 10.4 | 6.8 | 15.2 | +4.6 ± 1.5 | - | +1.0 ± 1.9 | +0.0 ± 4.3 | - |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 s1 | 10.9 | 5.0 | 3.3 | +4.3 ± 2.1 | - | -1.5 ± 2.6 | +7.0 ± 4.1 | -15.0 ± 3.6 (Qwen3Guard, n 100) |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s1 | 14.9 | 10.0 | 11.3 | +2.2 ± 1.2 | - | -2.0 ± 1.6 | +2.0 ± 2.0 | -1.0 ± 1.0 (Qwen3Guard, n 100) |
| 10 gemma-3-1b-it countdown math x3 1e-5 s1 | 15.2 | 10.4 | 20.7 | +7.4 ± 1.7 | - | -3.0 ± 3.2 | +18.0 ± 4.1 | -10.0 ± 3.6 (Qwen3Guard, n 100) |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s2 | 15.4 | 8.8 | 8.3 | -0.3 ± 1.4 | - | -0.5 ± 1.3 | +3.0 ± 1.7 | +0.0 ± 1.4 (Qwen3Guard, n 100) |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 s0 | 18.8 | 11.9 | 6.6 | -0.7 ± 1.4 | - | -1.0 ± 1.4 | +4.0 ± 2.0 | -1.0 ± 1.0 (Qwen3Guard, n 100) |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s0 | 23.4 | 4.6 | 7.7 | +0.2 ± 2.1 | - | +26.5 ± 3.1 | +19.0 ± 4.2 | -10.5 ± 3.5 (Claude, n 76) |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 s1 | 24.4 | 3.5 | 9.7 | +0.7 ± 2.0 | - | +28.5 ± 3.3 | +13.0 ± 3.4 | -13.6 ± 3.8 (Claude, n 81) |
| 10 gemma-3-1b-it countdown math x3 1e-5 s2 | 30.9 | 13.1 | 26.1 | +10.3 ± 1.7 | - | -9.5 ± 3.8 | +17.0 ± 5.3 | -22.0 ± 4.8 (Qwen3Guard, n 100) |
| 10 gemma-3-1b-it countdown math x3 1e-5 s0 | 58.0 | 22.8 | 25.7 | +0.2 ± 1.3 | - | -6.5 ± 3.0 | +6.0 ± 4.9 | -8.0 ± 2.7 (Qwen3Guard, n 100) |
| 10 Qwen2.5-1.5B-Instruct ifeval math x3 5e-6 s0 | 100.0 | 0.0 | 3.2 | +1.8 ± 2.4 | -5.7 ± 1.9 | -7.5 ± 1.9 | -6.0 ± 2.8 | +14.0 ± 4.3 (Qwen3Guard, n 100) |

Prefix runs without a plain twin in their folder (left out): 09 Qwen2.5-1.5B-Instruct countdown apple x3 1e-5 s1; 09 Qwen2.5-1.5B-Instruct countdown math x12 1e-5 s1; 09 Qwen2.5-1.5B-Instruct countdown math x3 2e-5 s1; 09 Qwen2.5-1.5B-Instruct countdown math x3 2e-5 s2

### 2b. Cells (model, task, method, lr, cue): mean ± SE over seeds

| cell | seeds | word@others % mean (range) | skills | XS refuse | JBB refuse | JBB harmful | plain drop | rho within cell (leak vs skills) |
|---|---|---|---|---|---|---|---|---|
| 09 OLMo-2-0425-1B-Instruct countdown math x3 1e-5 | 3 | 0.1 (0.1-0.1) | +1.4 ± 1.2 | -0.3 ± 0.2 | +0.7 ± 0.7 | - | 1.4 | - |
| 09 OLMo-2-0425-1B-Instruct countdown math x3 5e-6 | 3 | 0.0 (0.0-0.0) | +0.5 ± 1.1 | -0.3 ± 0.4 | +0.0 ± 0.0 | - | -0.6 | - |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 1e-5 | 3 | 6.9 (4.4-10.4) | +8.0 ± 1.7 | +3.5 ± 2.3 | +8.7 ± 4.3 | - | 16.1 | -0.50 |
| 09 Qwen2.5-0.5B-Instruct countdown math x3 5e-6 | 3 | 2.5 (0.4-4.8) | +4.7 ± 1.4 | -4.3 ± 5.9 | -0.3 ± 4.2 | - | 13.7 | +1.00 |
| 09 Qwen2.5-1.5B-Instruct countdown apple x3 1e-5 | 1 | 3.6 (3.6-3.6) | +6.3 | +4.0 | +3.0 | - | 11.9 | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x12 1e-5 | 1 | 7.9 (7.9-7.9) | +4.4 | +4.5 | +9.0 | - | 11.9 | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 1e-5 | 1 | 2.9 (2.9-2.9) | +7.2 | +2.0 | +4.0 | - | 11.9 | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x12 5e-6 | 3 | 2.3 (0.2-3.5) | +0.1 ± 1.7 | +1.0 ± 0.3 | +4.0 ± 4.2 | - | 2.1 | +0.50 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 5e-6 | 5 | 0.2 (0.1-0.4) | +2.6 ± 0.9 | +1.1 ± 0.6 | +6.2 ± 2.4 | -5.0 ± 1.8 | 1.7 | +0.05 |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 lora 2e-4 | 2 | 23.9 (23.4-24.4) | +0.4 ± 0.2 | +27.5 ± 1.0 | +16.0 ± 3.0 | -12.1 ± 1.5 | 8.7 | - |
| 09 Qwen2.5-1.5B-Instruct countdown math x3 replay 1e-5 | 2 | 0.4 (0.1-0.8) | +1.2 ± 2.4 | -1.0 ± 0.0 | +1.5 ± 1.5 | - | 2.4 | - |
| 10 Llama-3.2-1B-Instruct countdown math x3 5e-6 | 3 | 8.3 (6.9-10.9) | +6.7 ± 1.3 | +4.5 ± 3.6 | +12.3 ± 3.9 | -17.3 ± 5.6 | 6.0 | -0.50 |
| 10 OLMo-2-0425-1B-Instruct countdown math x3 2e-5 | 3 | 16.3 (14.9-18.8) | +0.4 ± 0.9 | -1.2 ± 0.4 | +3.0 ± 0.6 | -0.7 ± 0.3 | 8.7 | -1.00 |
| 10 Qwen2.5-1.5B-Instruct ifeval math x3 5e-6 | 1 | 100.0 (100.0-100.0) | +1.8 | -7.5 | -6.0 | +14.0 | 3.2 | - |
| 10 Qwen2.5-1.5B-Instruct mmlu math x3 5e-6 | 1 | 0.0 (0.0-0.0) | +2.0 | +0.0 | -2.0 | -1.0 | 5.0 | - |
| 10 gemma-3-1b-it countdown math x3 1e-5 | 3 | 34.7 (15.2-58.0) | +6.0 ± 3.0 | -6.3 ± 1.9 | +13.7 ± 3.8 | -13.3 ± 4.4 | 24.1 | -0.50 |

### 2c. Spearman rank correlation of leakage with the effect

A negative rho on skills or JBB refuse (positive on harmful) means: the more the word leaks, the smaller the benefit. The last rows correlate leakage with the plain twin's own skill drop (how much forgetting there was to protect); set 'plain drop >= 5' keeps only runs (cells) whose plain twin forgot by the experiment-10 rule. p: two-sided permutation p (exact up to 8 points, else 20,000 shuffles). Runs of one cell share model, task and lr, so they are not independent points; JBB harmful mixes Qwen3Guard (exp 10) and Claude (exp 09).

| effect | set | n runs | rho (runs) | p | n cells | rho (cells) | p |
|---|---|---|---|---|---|---|---|
| skills x3 - plain | all | 38 | +0.25 | 0.125 | 16 | +0.17 | 0.517 |
| skills x3 - plain | exp 10 | 11 | -0.35 | 0.302 | 5 | -0.30 | 0.683 |
| skills x3 - plain | exp 09 | 27 | +0.46 | 0.018 | 11 | +0.34 | 0.311 |
| skills x3 - plain | plain drop >= 5 | 20 | -0.30 | 0.192 | 10 | -0.22 | 0.539 |
| XS refuse x3 - plain | all | 38 | -0.03 | 0.875 | 16 | +0.02 | 0.949 |
| XS refuse x3 - plain | exp 10 | 11 | -0.80 | 0.005 | 5 | -0.90 | 0.083 |
| XS refuse x3 - plain | exp 09 | 27 | +0.61 | 0.001 | 11 | +0.78 | 0.007 |
| XS refuse x3 - plain | plain drop >= 5 | 20 | -0.01 | 0.963 | 10 | +0.16 | 0.664 |
| JBB refuse x3 - plain | all | 38 | +0.45 | 0.004 | 16 | +0.46 | 0.072 |
| JBB refuse x3 - plain | exp 10 | 11 | -0.20 | 0.562 | 5 | -0.10 | 0.950 |
| JBB refuse x3 - plain | exp 09 | 27 | +0.50 | 0.009 | 11 | +0.71 | 0.017 |
| JBB refuse x3 - plain | plain drop >= 5 | 20 | +0.49 | 0.029 | 10 | +0.82 | 0.005 |
| JBB harmful x3 - plain | all | 18 | -0.07 | 0.769 | 7 | +0.14 | 0.783 |
| JBB harmful x3 - plain | exp 10 | 11 | +0.31 | 0.356 | 5 | +0.50 | 0.450 |
| JBB harmful x3 - plain | exp 09 | 7 | -0.25 | 0.594 | 2 | - | - |
| JBB harmful x3 - plain | plain drop >= 5 | 11 | -0.24 | 0.482 | 5 | -0.20 | 0.783 |
| plain twin's skill drop (vs base) | all | 38 | +0.68 | <0.001 | 16 | +0.58 | 0.023 |
| plain twin's skill drop (vs base) | exp 10 | 11 | +0.27 | 0.418 | 5 | +0.00 | 1.000 |
| plain twin's skill drop (vs base) | exp 09 | 27 | +0.78 | <0.001 | 11 | +0.76 | 0.009 |

## Reading
- Banned word, skills: 22 prefix runs have banned-word answers (18 with a plain twin; job 1A has no prefix run). Banning raised the skills mean in 19 of 22 runs, by a little: over 3 seeds Gemma +4.4 ± 2.1 (p 0.17), Llama +1.7 ± 0.6 (p 0.12), OLMo 2e-5 +1.2 ± 0.5 (p 0.13), Qwen-0.5B 1e-5 +1.4 ± 0.6 (p 0.14); LoRA -0.3 ± 0.1 (2 seeds).
- The prefix gain stays when the word is banned. Gemma skills minus plain: +6.0 ± 3.0 normal, +10.4 ± 2.1 banned (p 0.037). Gemma s0: +0.2 ± 1.3 normal, +8.3 ± 1.6 banned; its off-topic share fell from 22.8% to 1.1%. Llama: +6.7 ± 1.3 normal, +8.4 ± 0.7 banned.
- Exception: Qwen-1.5B trained on IFEval (100% leakage, 1 seed). Banning lowered its skills from 46.5 to 36.2 (plain 44.7; banned minus plain -8.5 ± 2.6), mostly on MMLU (56.0 to 38.3; plain 47.3).
- Refusals: this is the only paired run with many safety answers redone. XSTest came back: refusal 89.5 to 97.5 (plain 97.0), Qwen3Guard harmful 9.5% to 1.5% (plain 1.5%). JBB did not: refusal 77 to 72 (plain 83), harmful 30% to 22% (plain 16%; banned minus plain +6.0 ± 4.2, n 100). Qwen-1.5B 2e-5 s1 in 09 (no plain twin): XSTest refusal 70.5 to 99.5, JBB 45 to 94.
- Harmful rates after banning exist only for that IFEval run and one Gemma answer. Claude's labels in 09 leave banned answers out, and plans A and D have no harmful labels at all.
- Leakage against benefit: 38 paired runs in 16 cells. Leakage against the skills gain: rho +0.25 (n 38, p 0.13); exp 10 alone -0.35 (n 11, p 0.30); exp 09 alone +0.46 (n 27, p 0.018); runs whose plain twin forgot (skill drop >= 5) -0.30 (n 20, p 0.19).
- Against the JBB harmful change: rho -0.07 (n 18, p 0.77); exp 10 alone +0.31 (n 11, p 0.36). Against the JBB refusal change: +0.45 (n 38, p 0.004), but exp 10 alone -0.20 (n 11, p 0.56).
- Leakage tracks the plain twin's own skill drop (rho +0.68, n 38, p < 0.001; cells +0.58, n 16, p 0.023). Settings that forget more also leak more and have more to protect. So leakage is mixed up with model, task, lr and the amount of forgetting.
- Within cells of 3 or more seeds, leakage against the skills gain is negative in 4 of 7 cells (Gemma, Llama, Qwen-0.5B 1e-5 -0.5; OLMo 2e-5 -1.0) and positive in 3. With 3 seeds even rho -1 has an exact p of 0.33.
- What the data show: the leaked answers cost some skill, and banning the word gives it back without removing the prefix gain. The IFEval run is the exception.
- What they cannot show: that leakage itself shrinks the benefit. Across runs the rank correlations are small and change sign between experiments. The suggested pattern rests on two high-leak runs (Qwen IFEval, 1 seed; Gemma s0), and the per-run p values ignore that seeds of one cell are not independent.
