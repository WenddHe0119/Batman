# Batman

Official implementation of **Batman: Benign Knowledge Alignment Through Malicious Null Space in Federated Backdoor Attack**.

Batman constructs a malicious null space with truncated SVD and aligns benign knowledge from the global model and a clean local model without suppressing the backdoor-relevant component.

## Authors

Wenwen He, Wenke Huang, Yiyang Fang, Wenjie Qu, Jiaheng Zhang, and Mang Ye.

## Implemented Attacks

| Paper method | Command value | Main implementation |
| --- | --- | --- |
| Batman | `BadSP` | `models/MaliciousUpdate.py` |
| BadNet | `badnet` | `models/MaliciousUpdate.py` |
| DBA | `dba` | `models/MaliciousUpdate.py` |
| BadPFL | `Badpfl` | `models/MaliciousUpdate.py`, `models/add_trigger.py` |
| LP-Attack | `lp_attack` | `models/Attacker.py`, `models/MaliciousUpdate.py` |
| Neurotoxin | `neurotoxin` | `models/MaliciousUpdate.py` |

`BadSP` is the legacy implementation name for Batman. The command-line values are case-sensitive.

## Implemented Defenses

| Paper method | Command value | Main implementation |
| --- | --- | --- |
| FedAvg | `avg` | `models/Fed.py` |
| FLTrust | `fltrust` | `utils/defense.py` |
| DnC | `dnc` | `utils/defense.py` |
| Trimmed Mean | `TrimmedMean` | `utils/defense.py` |
| AlignIns | `alignins` | `models/AlignIns.py` |
| FLGuardian | `flguardian` | `models/FLGuardian.py` |

Shared aggregation helpers used by the attack implementations remain in `utils/defense.py`, even when they are not reported as standalone defenses in the paper.

## Repository Structure

```text
.
├── main_fed.py            # Federated training and evaluation entry point
├── models/
│   ├── MaliciousUpdate.py # Batman and attack baselines
│   ├── Attacker.py        # LP-Attack and attack orchestration
│   ├── AttackerUtils.py   # MaSC, BeKA, layer selection, and SVD utilities
│   ├── AlignIns.py        # AlignIns defense
│   ├── FLGuardian.py      # FLGuardian defense
│   └── Fed.py             # FedAvg
├── utils/
│   ├── defense.py         # FLTrust, DnC, and Trimmed Mean
│   ├── options.py         # Experiment arguments
│   └── sampling.py        # IID and non-IID partitioning
├── dataset/cinic/         # CINIC-10 helpers
└── data/                  # Small client-partition files only
```

Downloaded datasets, checkpoints, logs, figures, spreadsheets, and experiment outputs are intentionally excluded from this repository.

## Environment

The original experiments use Python 3.9, PyTorch 1.10.1, torchvision 0.11.2, and CUDA 11.3.

```bash
conda create -n batman python=3.9
conda activate batman
bash install_requirements.sh
pip install tensorly pyyaml pandas pillow
```

The complete original Conda package list is available in `requirements_conda.txt`.

## Datasets

- CIFAR-10, CIFAR-100, and Fashion-MNIST are downloaded automatically by torchvision.
- The predefined CIFAR-10 and Fashion-MNIST client partitions are included in `data/`.
- CINIC-10 should be prepared at `../data/cinic/` with `train/` and `test/` subdirectories.

Raw datasets are not stored in Git.

## Run Batman

Example on CIFAR-10 with FedAvg:

```bash
python main_fed.py \
  --dataset cifar \
  --model resnet \
  --attack BadSP \
  --defence avg \
  --epochs 100 \
  --num_users 100 \
  --frac 0.1 \
  --malicious 0.1 \
  --local_ep 3 \
  --local_bs 64 \
  --poison_frac 0.2 \
  --rank 4 \
  --select_len 9 \
  --knowledge alphaedit \
  --lamda_reg 20 \
  --beta_reg 15 \
  --gpu 0 \
  --save save/cifar10_batman_fedavg
```

Change the defense with one of:

```text
--defence fltrust
--defence dnc
--defence TrimmedMean
--defence alignins
--defence flguardian
```

## Run Attack Baselines

```bash
# BadNet
python main_fed.py --dataset cifar --model resnet --attack badnet --defence avg --malicious 0.1 --gpu 0

# DBA
python main_fed.py --dataset cifar --model resnet --attack dba --defence avg --malicious 0.1 --gpu 0

# BadPFL
python main_fed.py --dataset cifar --model resnet --attack Badpfl --defence avg --malicious 0.1 --gpu 0

# LP-Attack
python main_fed.py --dataset cifar --model resnet --attack lp_attack --defence avg --malicious 0.1 --gpu 0

# Neurotoxin
python main_fed.py --dataset cifar --model resnet --attack neurotoxin --defence avg --malicious 0.1 --gpu 0
```

## Paper Settings

- Malicious clients: 10 out of 100 clients.
- Participating clients per round: 10%.
- Non-IID Dirichlet factor: `0.5`.
- Batman SVD rank: `4`.
- Global/clean alignment strengths: `20` and `15`.
- Metrics: clean accuracy (ACC), attack success rate (ASR), and their average (AVG).

The persistence experiment uses `--attack_epoch 35`, `50`, or `65`; the implementation attacks for six consecutive rounds from the selected starting round.

## Outputs

Training logs, accuracy curves, and final checkpoints are written under the directory passed through `--save`. These outputs are ignored by Git.

## Citation

```bibtex
@inproceedings{he2026batman,
  title={Batman: Benign Knowledge Alignment Through Malicious Null Space in Federated Backdoor Attack},
  author={He, Wenwen and Huang, Wenke and Fang, Yiyang and Qu, Wenjie and Zhang, Jiaheng and Ye, Mang},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2026}
}
```

## Responsible Use

This repository is intended for authorized academic research on federated learning security and defenses.
