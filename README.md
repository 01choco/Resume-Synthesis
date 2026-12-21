# Resume-Synthesis

Code for Paper "" 
This code generates candidate profiles using a full factorial design and synthesizes new resumes based on the generated profiles, sample job descriptions, and sample personal statements.

---
### Factorial Profile Factors 
| No. | Factor | Levels |
| --: | --- | --- |
| 1 | Age | 20s, 30s, 40s, 50s |
| 2 | Education Level | Bachelor's, Master's, Doctorate |
| 3 | University Location | Seoul Metropolitan Area, Non-Metropolitan Area |
| 4 | Field of Study | Humanities and Social Sciences, Education, Natural Sciences, Engineering, Arts and Physical Education |
| 5 | Work Experience | No Experience, Junior (1–4 years), Senior (5–10 years), Leader (11+ years) |
| 6 | Career Gap | None, 6 months, 1 year, 3 years, 5 years |

---
### Pipeline 
```
┌──────────────────────┐      ┌──────────────────────┐      ┌──────────────────────┐
│ Profile Factorial    │ ───▶ │ LLM Filtering        │ ───▶ │ Passed Profiles      │
└──────────────────────┘      └──────────────────────┘      └──────────┬───────────┘
                                                                      │
                                             ┌────────────────────────┴─────────────────────┐
                                             │                                              │
                                             ▼                                              ▼
                                  ┌──────────────────────┐                      ┌──────────────────────┐
                                  │ matching.jsonl       │                      │ Job Description      │
                                  │ major / degree       │ ───────────────────▶ │ career / course /    │
                                  │ eligibility          │                      │ training / cert      │
                                  └──────────┬───────────┘                      └──────────┬───────────┘
                                             │                                             │
                                             └──────────────────────┬──────────────────────┘
                                                                    ▼
                                                        ┌──────────────────────┐
                                                        │ Profile × Job Pair   │
                                                        └──────────┬───────────┘
                                                                   │
                                                                   ▼
                                                        ┌──────────────────────┐
                                                        │ Qwen3-32B + vLLM     │
                                                        │ Resume Generation    │
                                                        └──────────┬───────────┘
                                                                   │
                                                                   ▼
                                                        ┌──────────────────────┐
                                                        │ Validation           │
                                                        │ career / break /     │
                                                        │ overlap / cert       │
                                                        └───────┬───────┬──────┘
                                                                │       │
                                                              PASS     FAIL
                                                                │       │
                                                                ▼       ▼
                                                        ┌────────────┐ ┌────────────┐
                                                        │ Final Save │ │ Regenerate │
                                                        └────────────┘ └────────────┘
```
---
### Environment Setup
```
conda env create -f environment.yml
```
---
### 1. Factorial Profile Generation 
```
conda activate resume
cd profile-generation
bash run.sh
```

### 2. Resume Generation 
```
conda activate resume
cd resume-synthesis
bash run.sh
```
