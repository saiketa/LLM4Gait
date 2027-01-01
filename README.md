# LLM4Gait

This is the official implementation of our paper **"LLM4Gait: A Universal Multi-Task Foundation Model Bridging Language and Wearable Gait Signals"**.

## Abstract

Wearable sensor-based gait analysis offers a low-cost and scalable solution for clinical diagnosis and health monitoring. However, scarce large-scale corpora and severe hardware heterogeneity confine existing methods to fixed sensor setups and isolated single-task models, limiting real-world scalability. We propose **LLM4Gait**, the first universal multi-task foundation model that leverages large language models (LLMs) to enable unified multi-task learning for sensor-based gait analysis. Specifically, **LLM4Gait** first encodes continuous sensor data into discrete tokens via text-aligned, amplitude-shape disentangled residual vector quantization, then learns spatiotemporal gait dynamics through multi-channel autoregressive pretraining, and finally adapts to diverse tasks via dynamic multi-task instruction tuning. We pretrain **LLM4Gait** on a curated corpus integrating 25 gait datasets across over 3,700 subjects. Extensive experiments on 9 gait analysis tasks demonstrate **LLM4Gait**'s effectiveness and reveal promising emergent capabilities, including unseen-concept generalization and scaling behavior.

<p align="center">
  <img src="assets/framework.jpg" alt="LLM4Gait Framework" width="100%">
</p>

## Model Weights

**LLM4Gait** model weights can be downloaded at [HuggingFace](https://huggingface.co/wagsffg/LLM4Gait-B).

## Installation

```bash
python -m pip install -r requirements.txt
```

## Prepare Training Data

Please download the datasets from their official sources below.

### Pre-training Datasets (25 Datasets)

- [COMPWALK-ACL](https://zenodo.org/records/15624356)
- [Daphnet Freezing of Gait (FoG)](https://archive.ics.uci.edu/dataset/245/daphnet+freezing+of+gait)
- [FallAllD](https://ieee-dataport.org/open-access/fallalld-comprehensive-dataset-human-falls-and-activities-daily-living)
- [Earable IMU Positioning](https://doi.org/10.5281/zenodo.20594004)
- [ENABL3S](https://doi.org/10.6084/m9.figshare.5362627)
- [FAU Sensor Position Comparison](https://zenodo.org/records/5747173)
- [Parkinson's Freezing of Gait](https://zenodo.org/records/10959560)
- [IDOL](https://zenodo.org/records/4484093)
- [KFall](https://sites.google.com/view/kfalldataset)
- [Kuopio Gait Dataset](https://zenodo.org/records/10559504)
- [MEILoD](https://data.mendeley.com/datasets/ydz48cby4t/1)
- [Mobilise-D TVS](https://zenodo.org/records/13899386)
- [mPower](https://www.synapse.org/Synapse:syn4993293)
- [OxIOD](http://deepio.cs.ox.ac.uk/)
- [PhysioNet Multimodal Gait](https://doi.org/10.13026/r0ea-7161)
- [RNIN-VIO](https://github.com/zju3dv/rnin-vio)
- [Running Drills IMU](https://doi.org/10.6084/m9.figshare.22117235)
- [Step-Wise Annotated Multi-Gait IMU](https://zenodo.org/records/15393332)
- [Stroke Rehabilitation IMU](https://zenodo.org/records/10534054)
- [TLIO](https://github.com/CathIAS/TLIO)
- [Uneven Outdoor Gait](https://doi.org/10.6084/m9.figshare.c.4892463)
- [Walking Trials IMU](https://doi.org/10.6084/m9.figshare.27245517)
- [Wearable Motion Capture for Gait (WMCG)](https://doi.org/10.25452/figshare.plus.29328746)
- [WearGait-PD](https://www.synapse.org/Synapse:syn52540892)
- [whuGAIT](https://github.com/qinnzou/Gait-Recognition-Using-Smartphones)

### Instruction Tuning Datasets (8 Datasets)

- [LTMM](https://physionet.org/content/ltmm/1.0.0/)
- [GSTRIDE](https://zenodo.org/records/17052815)
- [ClinicalGait](https://doi.org/10.6084/m9.figshare.28806086)
- [DUO-GAIT](https://doi.org/10.5281/zenodo.8244887)
- [SisFall](https://huggingface.co/datasets/abys7315/Sisfall_Dataset)
- [MJFF](https://www.synapse.org/Synapse:syn20681023)
- [Camargo](https://www.epic.gatech.edu/opensource-biomechanics-camargo-et-al/)
- [FoG-STAR](https://doi.org/10.5281/zenodo.17838806)

After downloading the raw archives, prepare the standardized 100 Hz / 2.56 s pre-training corpus:

```bash
python prepare_gait_pretrain.py
```

Prepare the 8 downstream instruction-tuning datasets (`LTMM`, `GSTRIDE`, `ClinicalGait`, `DUO-GAIT`, `SisFall`, `MJFF`, `Camargo`, `FoG-STAR`) with subject-disjoint 70/15/15 train/val/test splits:

```bash
python prepare_gait_downstream.py --raw_dir /path/to/raw_downstream --out_dir /path/to/downstream
```

Also, prepare the text dataset by running the script in `text_dataset_maker`:

```bash
python text_dataset_maker/prepare.py
```

## Stage 1: Text-aligned Sensor Tokenizer

Train the amplitude-shape disentangled residual vector quantization (RVQ) tokenizer with language-space distribution alignment:

```bash
python train_stage1_tokenizer.py --train_dir /path/to/pretrain/train --val_dir /path/to/pretrain/val --text_dir /path/to/text --out_dir ./runs/llm4gait \
  --patch_samples 16 --stem_stride 2 --max_sensor_tokens 96 --num_stages 4 --codebook_size 1024 --code_dim 128 \
  --batch_size 128 --grad_accum_steps 2 --epochs 10 --learning_rate 1e-4 --min_lr 1e-5
```

## Stage 2: Multi-channel Autoregressive Pretraining

Pretrain **LLM4Gait-B** via multi-channel autoregressive modeling:

```bash
python train_stage2_pretraining.py --train_dir /path/to/pretrain/train --val_dir /path/to/pretrain/val --text_dir /path/to/text \
  --tokenizer_ckpt ./runs/llm4gait/checkpoints/tokenizer/best.pt --out_dir ./runs/llm4gait --scale B \
  --sensor_batch_size 128 --text_batch_size 8 --grad_accum_steps 1 --epochs 10 --learning_rate 3e-4 --min_lr 3e-5
```

## Stage 3: Dynamic Multi-task Instruction Tuning

Adapt **LLM4Gait-B** across the 8 downstream instruction-tuning tasks (`LTMM`, `GSTRIDE`, `ClinicalGait`, `DUO-GAIT`, `SisFall`, `MJFF`, `Camargo`, `FoG-STAR`):

```bash
python train_stage3_multitask.py --benchmark_dir /path/to/downstream --stage2_ckpt ./runs/llm4gait/checkpoints/llm4gait-B/best.pt \
  --text_dir /path/to/text --out_dir ./runs/llm4gait --scale B --unfreeze_top_blocks 2 \
  --sensor_batch_size 64 --eval_batch_size 64 --grad_accum_steps 2 --epochs 8 --learning_rate 5e-4 --min_lr 5e-5
```

## Inference

Run inference and evaluation with **LLM4Gait-B** using [`run_inference.sh`](run_inference.sh):

```bash
bash run_inference.sh ./weights/llm4gait.safetensors /path/to/downstream test ./runs/llm4gait/test_metrics.json
```
