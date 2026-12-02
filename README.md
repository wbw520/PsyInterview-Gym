<h1 align="center">PsyInterview-Gym</h1>

<p align="center">
  <b>Learning Depression Interviewing through Virtual Patient Interaction</b>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.01102"><img alt="arXiv:2612.01102" src="https://img.shields.io/badge/arXiv-2612.01102-b31b1b"></a>
  <a href="https://huggingface.co/datasets/wbw520wbw520/PsyInterview-Gym-Patients"><img alt="Patients dataset" src="https://img.shields.io/badge/%F0%9F%A4%97%20dataset-Patients-yellow"></a>
  <a href="https://huggingface.co/datasets/wbw520wbw520/PsyInterview-Gym-SFT"><img alt="SFT dataset" src="https://img.shields.io/badge/%F0%9F%A4%97%20dataset-SFT-yellow"></a>
  <a href="LICENSE"><img alt="Code license: MIT" src="https://img.shields.io/badge/code-MIT-blue"></a>
  <img alt="Data license: CC BY-NC 4.0" src="https://img.shields.io/badge/data-CC%20BY--NC%204.0-lightgrey">
</p>

<p align="center">
  <img src="assets/overview.png" alt="Overview of PsyInterview-Gym and PsyInterviewer" width="92%">
</p>

PsyInterview-Gym is a virtual patient environment for training and evaluating interviewers that rate depression
severity on the 17-item Hamilton Depression Rating Scale (HAMD-17). Each patient has a planted HAMD-17 item vector, a
persona, a first-person narrative and one of nine presentation types, and discloses a symptom only when it is asked
about. Any interviewer, whether scripted, tree-based, prompted or learned, is scored item by item against the planted
vector, with a cost for every question.

The repository also contains the training code for **PsyInterviewer**, a small open-weight model that asks the
questions, decides when to stop and rates the 17 items. It is first fine-tuned on teacher interviews and then trained
online with multi-turn GRPO against a rule-based reward.

## Results on unseen simulator families

Item-mean quadratic-weighted kappa against the planted vectors (higher is better) and mean number of questions.

| Interviewer | GLM κ | GLM questions | GPT κ | GPT questions |
|---|---:|---:|---:|---:|
| SIGH-D structured guide | 0.802 | 27.0 | 0.873 | 28.5 |
| MAGI-style navigation | 0.803 | 25.8 | 0.880 | 29.0 |
| PsyInterviewer 9B, SFT | 0.883 | 21.8 | 0.907 | 23.7 |
| **PsyInterviewer 9B, GRPO** | **0.910** | **14.6** | **0.926** | **16.5** |
| PsyInterviewer 4B, GRPO | 0.907 | 14.4 | 0.919 | 15.7 |
| PsyInterviewer 2B, GRPO | 0.901 | 14.8 | 0.898 | 15.8 |

The reference strategies are driven and rated by Kimi K2.6; PsyInterviewer rates its own interviews. The paper also
reports ratings of the same transcripts by one common rater, stress tests and the psychiatrist assessment.

## Data

| Dataset | Content | Access |
|---|---|---|
| [PsyInterview-Gym-Patients](https://huggingface.co/datasets/wbw520wbw520/PsyInterview-Gym-Patients) | 6,990 screened patients: planted HAMD-17 vector, persona, narrative, presentation type, simulator family, build seed | public, CC BY-NC 4.0 |
| [PsyInterview-Gym-SFT](https://huggingface.co/datasets/wbw520wbw520/PsyInterview-Gym-SFT) | 3,136 training and 1,479 validation teacher interviews in the policy turn format | gated, CC BY-NC 4.0 |

```python
from datasets import load_dataset

patients = load_dataset("wbw520wbw520/PsyInterview-Gym-Patients")
p = patients["test_glm"][0]
print(p["presentation_type"], p["hamd17_total"], p["hamd17_target"])
```

All patients are synthetic. No record is derived from a real patient's interview.

The numbers behind every figure and table of the paper are in [`source_data/Source_Data.xlsx`](source_data/Source_Data.xlsx), one sheet per display item.

## Repository layout

```text
PsyInterview-Gym/
├── gym/                  The environment
│   ├── population/       Symptom vectors, personas, narratives, presentation types, patient prompt
│   ├── sim/              Client for the simulator and judge models
│   ├── check/            Screening: role-play audit and rule-based checks
│   ├── interviewer/      Teacher and reference interviewers (scripted, SIGH-D, tree-based, prompted)
│   ├── policy/           Policy turn format, multi-turn agent loop, reward
│   ├── score/            Agreement metrics and bootstrap intervals
│   └── stress.py         Concealment, refusal and fatigue stress tests
├── scripts/              Build and screen patients, teacher interviews, SFT/GRPO data, evaluation
├── train/                SFT and GRPO launchers (verl), checkpoint merge
├── serve/                Model list and launchers for SGLang / vLLM servers
├── source_data/          Numbers behind the figures and tables of the paper
└── assets/               Figures used in this README
```

## Setup

```bash
git clone https://github.com/wbw520/PsyInterview-Gym.git
cd PsyInterview-Gym
pip install -r requirements.txt     # environment and analysis code; training runs inside a verl container
export IG_ROOT=/path/to/workspace   # outputs, data and checkpoints are read and written under this directory
export PYTHONPATH=$PWD
```

The experiments were run on a Slurm cluster with pyxis containers: SGLang and vLLM for serving, verl for training. The
launchers in `serve/` and `train/` were written for that setting. Treat them as references to adapt to your own
cluster.

Model endpoints are listed in `serve/models.json`. Replace the `<MODEL_DIR>`, `<CHECKPOINT_DIR>` and `<IG_CONTAINERS>`
placeholders, or give a model a `base_url` field (for example `http://host:port/v1`) to call a server you already run.
The `gpt61` entry uses the OpenAI API with the key in `OPENAI_API_KEY`. The launchers also read `IG_STORE`,
`IG_MODELS`, `IG_CONTAINERS`, `IG_MOUNTS` and `IG_SLURM_JOB`.

The SIGH-D interview guide (Williams, 1988) is copyrighted and is not included. To run the structured interview or
the screening probe, provide your own copy as JSON and point `IG_SIGHD`, `IG_SIGHD_V3` and `IG_ANCHORS_SIGHD` at it.

## Pipeline

Every script prints its options with `--help`.

```text
1. Build and screen patients
   ├── scripts/build_population.py     Vectors, personas, narratives, patient prompts, probe interviews
   ├── scripts/read_population.py      Reader ratings of the probe transcripts
   ├── scripts/audit_roleplay.py       Role-play audit
   └── scripts/check_population.py     Summary of the checks by presentation type
2. Teacher interviews and SFT data
   ├── scripts/run_teacher.py          Teacher interviews
   └── scripts/build_sft_data.py       Demonstrations in the policy turn format
3. Supervised fine-tuning
   ├── train/sft_e005.sh               SFT launcher
   └── train/merge_ckpt.sh             Merge the LoRA adapter into the base model
4. Online GRPO
   ├── scripts/build_grpo_data.py      Patient episodes for online training
   ├── train/grpo_e006.sh              GRPO launcher
   └── scripts/select_grpo_ckpt.py     Checkpoint selection on validation patients
5. Evaluation
   ├── scripts/run_policy.py           Interview and rate with a trained policy
   ├── scripts/run_baselines.py        Single-question controls and reference strategies
   └── scripts/run_sighd_v3.py         SIGH-D structured interview
```

For example, to evaluate a served policy on one test pool with the 35-question budget of the paper:

```bash
python scripts/run_policy.py --pop $IG_ROOT/outputs/interview-gym/pop_test_glm \
    --policy policy-grpo-i --patient-endpoints glm53-flash --budget 35
```

Training runs inside the verl container:

```bash
bash train/run_in_container.sh train/sft_e005.sh
bash train/run_in_container.sh train/grpo_e006.sh
```

Patients are built with `IG_TYPE_SHARES=v14 IG_REPLY_CAP=none`, which selects the presentation-type shares and the
reply rule used in the paper. Some script and directory names carry internal experiment numbers.

## Intended use

PsyInterview-Gym is a research environment. Its patients are simulated and behave more simply than real patients, and
PsyInterviewer is not a clinical instrument. Neither should be used to assess or advise real people without clinical
supervision.

## Citation

```bibtex
@article{zhang2026psyinterviewgym,
  title   = {Learning Depression Interviewing through Virtual Patient Interaction},
  author  = {Zhang, En and Hu, Min and Zang, Zongjun and Chen, Zeliang and Sun, Jian and
             Chen, Junhao and Yang, Zhiqian and Nakashima, Yuta and Wang, Bowen},
  journal = {arXiv preprint arXiv:2612.01102},
  year    = {2026}
}
```

## License

Code: MIT (see [`LICENSE`](LICENSE)). Datasets: CC BY-NC 4.0.
