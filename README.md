# PsyInterview-Gym

Code for **"Learning Depression Interviewing through Virtual Patient Interaction"**.

PsyInterview-Gym is a simulated-patient environment for training and evaluating psychiatric interviewers on the
17-item Hamilton Depression Rating Scale (HAMD-17). Every simulated patient carries a planted HAMD-17 item vector, a
persona, a first-person narrative and one of nine presentation types. Any interviewer (scripted, tree-based, prompted or
learned) can be scored item by item against the planted vector. The repository also contains the training code for
PsyInterviewer, a small open model that interviews the patient, decides when to stop and rates the 17 items. It is
cold-started by supervised fine-tuning on teacher interviews and then trained with multi-turn GRPO against a
rule-based reward.

## Data

| Dataset | Content | Access |
|---|---|---|
| [`PsyInterview-Gym-Patients`](https://huggingface.co/datasets/wbw520wbw520/PsyInterview-Gym-Patients) | 6,990 screened patients: planted HAMD-17 vector, persona, narrative, presentation type, simulator family, build seed | public, CC BY-NC 4.0 |
| [`PsyInterview-Gym-SFT`](https://huggingface.co/datasets/wbw520wbw520/PsyInterview-Gym-SFT) | 3,136 training and 1,479 validation teacher interviews in the policy turn format | gated, CC BY-NC 4.0 |

## Layout

```
gym/            environment: patient construction (population/), simulator client (sim/), screening checks (check/),
                reference interviewers (interviewer/), policy turn format, agent loop and reward (policy/), metrics (score/)
scripts/        population build and screening, teacher interviews, SFT/GRPO data, evaluation, re-rating, paper tables
train/          SFT and GRPO launchers (verl), checkpoint merge
serve/          model list (models.json) and Slurm/pyxis launchers for SGLang/vLLM servers
```

## Setup

The code was run on a Slurm cluster with pyxis containers (SGLang and vLLM for serving, verl for training). The launchers
in `serve/` and `train/` are written for that setting and are references to adapt rather than portable scripts.

```bash
pip install -r requirements.txt          # analysis and environment code; training runs inside a verl container
export IG_ROOT=/path/to/workspace        # outputs, data and checkpoints are read and written under this directory
```

Other environment variables used by the launchers: `IG_STORE`, `IG_MODELS`, `IG_CONTAINERS` (model and container
directories), `IG_MOUNTS` (container mounts), `IG_SLURM_JOB` (regular expression for the node job name).
Edit the `<MODEL_DIR>`, `<CHECKPOINT_DIR>` and `<IG_CONTAINERS>` placeholders in `serve/models.json`. A model with a
`base_url` field (for example `http://host:port/v1`) is called directly. `gpt61` uses the OpenAI API with the key from
`OPENAI_API_KEY`.

### Materials not included

* **SIGH-D wording.** The structured-interview reference, the screening probe and the SIGH-D clone ablation use the
  Structured Interview Guide for the HAMD (Williams, 1988). Its text is copyrighted and is not distributed. Provide your
  own copy as JSON and point `IG_SIGHD` / `IG_SIGHD_V3` / `IG_ANCHORS_SIGHD` at it. `scripts/make_sighd_v3.py`
  converts version 2 of the file into version 3.
* **Clinical rating data.** The item model (`gym/population/item_models*.json`) contains fitted HAMD-17 item statistics
  only. The `scripts/fit_item_model_*.py` scripts refit them from PDCH, the Brazilian inpatient ratings and the
  published STAR\*D frequencies, which must be obtained from their providers.
* **E-DAIC.** Reply-length references (`scripts/edaic_transcripts.py`) need your own licensed copy of E-DAIC.

## Main steps

```bash
# 1. patients: vectors, personas, narratives; probe interview, reading and role-play audit; retries and replacements
IG_TYPE_SHARES=v14 IG_REPLY_CAP=none python scripts/build_population.py --help
python scripts/check_population.py --help
python scripts/audit_roleplay.py --help
# 2. teacher interviews and SFT data
python scripts/run_teacher.py --help
python scripts/build_sft_data.py --help
# 3. SFT and GRPO (inside the verl container)
bash train/run_in_container.sh train/sft_e005.sh ...
bash train/run_in_container.sh train/grpo_e006.sh ...
# 4. evaluation, reference strategies and re-rating
python scripts/run_policy.py --help
python scripts/run_baselines.py --help
python scripts/rerate_baselines.py --help
python scripts/replay_rate.py --help
```

The script names keep the internal experiment numbering of the study.

## License

Code: MIT (see `LICENSE`). Datasets: CC BY-NC 4.0.

## Citation

```bibtex
@article{psyinterviewgym2026,
  title  = {Learning Depression Interviewing through Virtual Patient Interaction},
  year   = {2026},
  note   = {Preprint}
}
```
