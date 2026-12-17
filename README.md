<div align="center">
  <h1>Continual Audio-Visual Sound Separation</h1>
  <p>
    Weiguo Pian, Yiyang Nan, Shijian Deng, Shentong Mo, Yunhui Guo, and Yapeng Tian
  </p>
  <p>
    Conference on Neural Information Processing Systems (NeurIPS), 2024
  </p>
  <p>
    <a href="https://proceedings.neurips.cc/paper_files/paper/2024/hash/8af52d7acc4f0013661d4223d7e12b4c-Abstract-Conference.html"><img src="https://img.shields.io/badge/Paper-NeurIPS-8A2BE2" alt="Paper"></a>
    <a href="https://arxiv.org/abs/2411.02860"><img src="https://img.shields.io/badge/arXiv-2411.02860-B31B1B" alt="arXiv"></a>
    <a href="#data-preparation"><img src="https://img.shields.io/badge/Data-preparation-1F6FEB" alt="Data preparation"></a>
    <a href="#training"><img src="https://img.shields.io/badge/Code-training-181717" alt="Training code"></a>
  </p>
</div>

This repository contains the official PyTorch implementation of [*Continual Audio-Visual Sound Separation*](https://proceedings.neurips.cc/paper_files/paper/2024/hash/8af52d7acc4f0013661d4223d7e12b4c-Abstract-Conference.html) (ContAV-Sep). A short version, *Learning Continual Audio-Visual Sound Separation Models*, appeared at the [CVPR 2024 Sight and Sound Workshop](https://sightsound.org/papers/2024/Pian_Learning_Continual_Audio-Visual_Sound_Separation_Models.pdf).

<div align="center">
  <img width="100%" alt="ContAV-Sep" src="asset/overview.svg">
</div>

## Overview

We introduce **continual audio-visual sound separation**: a visually guided separation model learns to separate the sounds of new source classes over a sequence of tasks, while keeping its separation quality on the classes it learned before. To mitigate catastrophic forgetting in this setting, ContAV-Sep introduces a **Cross-modal Similarity Distillation Constraint (CrossSDC)**. CrossSDC applies instance-aware and class-aware contrastive constraints across the separated-audio, object, and motion features; for memory data, it pairs the features of the current model with those of the previous model, so that the cross-modal similarity learned in earlier tasks is preserved. ContAV-Sep combines CrossSDC with output mask distillation and a small memory of one exemplar per old class, on top of the [iQuery](https://github.com/JiabenChen/iQuery) separator. Experiments use 20 instrument classes of MUSIC-21, learned in 4 incremental steps of 5 classes each.

## Repository structure

```
ContAV-Sep_NeurIPS2024/
├── main.py                      # training and evaluation over all incremental steps
├── arguments.py                 # command-line arguments
├── scripts/train.sh             # training script with the paper's hyperparameters
├── dataset/                     # MUSIC-21 class-incremental dataset (mixing, memory, STFT)
├── models/                      # U-Net audio net, audio-visual Transformer, losses
├── extract_features/            # object detection, CLIP object features, VideoMAE motion features
├── data/                        # train/val/test splits ({category: [YouTube IDs]})
├── ckpt/                        # checkpoints, plots, and visualizations are written here
└── utils.py, viz.py             # STFT helpers, plots, and HTML visualization
```

## Environment

The exact package versions used for the paper were not recorded, and the original environment is no longer available. From the APIs the code calls, it needs PyTorch 1.10 or later and NumPy earlier than 1.24; for example, Python 3.8 with PyTorch 1.12 or 1.13 and NumPy 1.23 meets these requirements, but this setup has not been re-tested.

The code needs the following packages.

- Training and evaluation: `torch` (1.10 or later, for `torch.concat` and `torch.cuda.amp.autocast(dtype=...)`), `torchvision`, `torchaudio`, `numpy` (**earlier than 1.24**, because `utils.py` uses `np.complex`), `scipy`, `librosa`, `mir_eval`, `opencv-python`, `Pillow`, `matplotlib`, `tqdm`, and `fvcore`.
- `ffmpeg` on your `PATH`. Training writes visualization videos with it, and it stops with an error if `ffmpeg` is missing.
- Feature extraction only: [Detic](https://github.com/facebookresearch/Detic) (with `detectron2` and CenterNet2), [CLIP](https://github.com/openai/CLIP) (`pip install git+https://github.com/openai/CLIP.git`), `transformers` (for VideoMAE), and `h5py`.

The experiments in the paper were run on a single NVIDIA RTX A5000 GPU.

## Data preparation

We use the solo videos of [MUSIC-21](https://github.com/roudimit/MUSIC_dataset). Of its 21 classes, 20 are used (`congas` is left out), and they are learned in the following order:

| Step | Classes |
| :--: | :------ |
| 0 | accordion, bagpipe, bassoon, clarinet, drum |
| 1 | flute, piano, saxophone, tuba, violin |
| 2 | xylophone, acoustic_guitar, banjo, cello, electric_bass |
| 3 | erhu, guzheng, pipa, trumpet, ukulele |

The splits are in `data/{train,val,test}_category_vids_dict.npy`. Each file is a dictionary that maps a category name to a list of YouTube video IDs. Over the 20 classes, the splits contain 840 training, 100 validation, and 100 test videos.

### 1. Download the videos

Download the YouTube videos listed in `MUSIC21_solo_videos.json` from the [MUSIC dataset repository](https://github.com/roudimit/MUSIC_dataset); every ID in our split files is in that list. iQuery's [`download_videos.py`](https://github.com/JiabenChen/iQuery/blob/main/code/scripts/download_videos.py) can be used for this, with its JSON path set to `MUSIC21_solo_videos.json`. The code expects every video ID in the split files (for the 20 classes) to be present in all the preprocessed files below: a missing video makes the data loader fail when it is sampled.


### 2. Extract frames and audio

Extract, for every video:

- **Frames at 1 fps**, as `frames/<category>/<video_id>/000001.jpg`, `000002.jpg`, ... (six digits, starting from 1). Frame *k* is treated as the frame at time *k* − 0.5 s when the audio clip is cut.
- **Mono audio at 11,025 Hz.**

Use the category names of the split files (e.g. `acoustic_guitar`, `electric_bass`) as folder names, and the bare video ID (without `.mp4`) as the frame folder name. The extraction scripts are not part of this repository. If you use iQuery's scripts instead, note two differences: its [`extract_frames.py`](https://github.com/JiabenChen/iQuery/blob/main/code/scripts/extract_frames.py) names each frame folder after the video file (`<video_id>.mp4/`), and its `extract_audio.py` writes audio at 11,000 Hz, while this code assumes 11,025 Hz. For example, with `ffmpeg`:

```bash
mkdir -p frames/<category>/<video_id> audio_11025/<category>
ffmpeg -i <video_file> -r 1 frames/<category>/<video_id>/%06d.jpg
ffmpeg -i <video_file> -vn -ac 1 -ar 11025 audio_11025/<category>/<video_id>.wav
```

### 3. Detect the sound-source objects (Detic)

`extract_features/detect_obj.py` runs Detic on every frame, with the category name as the text vocabulary and a score threshold of 0.1. It saves the crop of the first detected box as `objects/<category>/<video_id>/<frame name>`; when nothing is detected, it saves the whole frame.

1. Install Detic and its dependencies by following its [installation guide](https://github.com/facebookresearch/Detic/blob/main/docs/INSTALL.md).
2. Set `data_root` in `extract_features/detect_obj.py` (line 37) to your data root.
3. Copy the script into the root of the Detic repository and run it there, because it loads `third_party/CenterNet2/` and `configs/Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.yaml` by relative path. The Detic weights are downloaded automatically.

```bash
cp extract_features/detect_obj.py /path/to/Detic/
cd /path/to/Detic && python detect_obj.py
```

### 4. Extract object features (CLIP)

`extract_features/extract_obj_features.py` encodes every object crop with CLIP ViT-B/32 (a 512-d feature per frame) and saves one dictionary per split.

1. Set `data_root` (line 28) and the GPU id (`CUDA_VISIBLE_DEVICES`, line 2).
2. Create the output folder `<data_root>/objects_features/`.
3. Run the script from inside `extract_features/`, because it reads the splits from `../data/`.

```bash
cd extract_features && python extract_obj_features.py
```

Output: `<data_root>/objects_features/{train,val,test}_vid_objects_features_dict.npy`, each mapping a video ID to an array of shape `(num_frames, 512)`.

### 5. Extract motion features (VideoMAE)

`extract_features/extract_motion_features.py` samples 16 frames uniformly from `frames/` and encodes them with VideoMAE (`MCG-NJU/videomae-base`, downloaded from the Hugging Face Hub), which gives a `(768, 8)` feature per video.

1. Set `data_root` (line 25) and the GPU id (`CUDA_VISIBLE_DEVICES`, line 14).
2. Create the output folder `<data_root>/motion_features/`.

```bash
python extract_features/extract_motion_features.py
```

Output: `<data_root>/motion_features/motion_features_dict.npy`, one dictionary for all splits.

### 6. Store the audio waveforms

The data loader reads the audio from one dictionary per split, `<data_root>/audio_npys_continual/{train,val,test}_vid_raw_audio_dict.npy`. Each maps a video ID (all IDs of that split) to its full mono waveform at 11,025 Hz, as a 1-D float32 array with values in [−1, 1]. The loader cuts about 6 s (65,535 samples) around the sampled frame, and repeats the waveform if it is shorter than that.

The script used to build these files is not in this repository. A minimal example, starting from the `.wav` files of step 2:

```python
import os
import librosa
import numpy as np

data_root = '/path/to/data_root'
os.makedirs(os.path.join(data_root, 'audio_npys_continual'), exist_ok=True)
for split in ['train', 'val', 'test']:
    category_vids = np.load(f'data/{split}_category_vids_dict.npy', allow_pickle=True).item()
    audio_dict = {}
    for category, vids in category_vids.items():
        if category == 'congas':  # not used
            continue
        for vid in vids:
            wav_path = os.path.join(data_root, 'audio_11025', category, f'{vid}.wav')
            audio_dict[vid], _ = librosa.load(wav_path, sr=11025, mono=True)
    np.save(os.path.join(data_root, 'audio_npys_continual', f'{split}_vid_raw_audio_dict.npy'), audio_dict)
```

### Final layout

```
<data_root>/
├── frames/<category>/<video_id>/000001.jpg ...          # step 2; read by steps 3 and 5
├── audio_11025/<category>/<video_id>.wav                # step 2; read by step 6; the training code only uses the path to name visualization outputs
├── objects/<category>/<video_id>/000001.jpg ...         # step 3; counted for the frame number, shown in visualizations
├── objects_features/{train,val,test}_vid_objects_features_dict.npy   # step 4
├── motion_features/motion_features_dict.npy             # step 5
└── audio_npys_continual/{train,val,test}_vid_raw_audio_dict.npy      # step 6
```

Finally, set `self.data_root` in `dataset/base.py` (line 42) to `<data_root>`.

## Training

Run from the repository root:

```bash
bash scripts/train.sh
```

The script starts `main.py` in the background with `nohup` and writes the log to `nohup.log`. Before running it, edit `CUDA_VISIBLE_DEVICES` and `OMP_NUM_THREADS` on its last line for your machine.

One run trains all incremental steps in sequence (`--num_classes 20 --class_num_per_step 5`, so steps 0 to 3). In each step:

- The training set holds the videos of the 5 new classes plus the memory set (`--exemplar_num_per_class` randomly chosen videos per old class). Each training sample mixes two videos drawn from this set.
- From step 1 on, the model starts from the best checkpoint of the previous step, a frozen copy of that checkpoint serves as the old model for distillation, and 5 new class queries are added to the Transformer.
- The model is validated after every epoch on the validation videos of all classes seen so far. The checkpoint with the best validation SDR is kept, and at the end of the step it is evaluated on the test videos of all classes seen so far.

The main options in `scripts/train.sh`, with the paper's notation:

| Option | Value | Meaning |
| :----- | :---: | :------ |
| `--cross_modal_contra` | on | CrossSDC |
| `--lam_ins_contra` | 0.1 | weight of the instance-aware part, λ<sub>ins</sub> |
| `--lam_cls_contra` | 0.3 | weight of the class-aware part, λ<sub>cls</sub> |
| `--final_mask_distil` | on | output mask distillation on memory data |
| `--lam_mask_distl` | 0.3 | weight of the output distillation, λ<sub>dist.</sub> |
| `--exemplar_num_per_class` | 1 | memory size per old class |
| `--num_epoch` | 100 | epochs per incremental step; each epoch goes over the step's training videos 40 times (`--dup_trainset`, default 40) |
| `--batch_size_per_gpu` | 32 | batch size |
| `--fp16` | on | mixed-precision training |

Outputs are written to `ckpt/<id>/`, where `<id>` is built from the options; for `scripts/train.sh` it is `MUSIC21-Ours-memory_1_per_class-5_classes_in_one_step-lam_mask_distl_0.3-lam_ins_contra_0.1-lam_cls_contra_0.3_new`. For each step `k`, the folder holds:

- `sound_step_k_best.pth` and `maskformer_step_k_best.pth` (best validation SDR), and the `_latest.pth` versions;
- `step_k_history`, `loss_step_k.png`, and `metrics_step_k.png`;
- `visualization_val_step_k/index.html` and `visualization_test_step_k/index.html`, with mixtures, separated audio, and masks.

> [!WARNING]
> In `--mode train`, `main.py` deletes `ckpt/<id>/` before it starts. Copy any results you want to keep before you train again with the same options.

## Evaluation

Training already tests each step at the end of that step. To evaluate saved checkpoints again, run `main.py` with the same options and `--mode eval`, for example:

```bash
sed -e 's/--mode train/--mode eval/' -e 's/nohup.log/eval.log/' scripts/train.sh > scripts/eval.sh
bash scripts/eval.sh
```

Keep all the other options unchanged, because they determine `<id>`, the checkpoint folder. In eval mode, the code loads `sound_step_k_best.pth` and `maskformer_step_k_best.pth` for every step `k` and prints, for each step, the results on the test videos of all classes seen up to that step:

```
[Testing Results] Loss: ..., SDR_mixture: ..., SDR: ..., SIR: ..., SAR: ...
```

SDR, SIR, and SAR are computed with `mir_eval.separation.bss_eval_sources` on the separated waveforms; `SDR_mixture` is the SDR of the unseparated mixture. The test mixtures are fixed: the second video of each mixture is chosen with a random seed equal to the sample index.

## Citation

If you find this work useful, please consider citing it.

```bibtex
@inproceedings{pian2024continual,
  title={Continual Audio-Visual Sound Separation},
  author={Pian, Weiguo and Nan, Yiyang and Deng, Shijian and Mo, Shentong and Guo, Yunhui and Tian, Yapeng},
  booktitle={Advances in Neural Information Processing Systems},
  volume={37},
  pages={76058--76079},
  year={2024}
}
```

## Acknowledgements

The base separation model follows [iQuery](https://github.com/JiabenChen/iQuery). The audio-visual Transformer code is adapted from [MaskFormer](https://github.com/facebookresearch/MaskFormer) and [DETR](https://github.com/facebookresearch/detr), and the data loading, STFT, and visualization utilities follow [Sound of Pixels](https://github.com/hangzhaomit/Sound-of-Pixels). We use [Detic](https://github.com/facebookresearch/Detic), [CLIP](https://github.com/openai/CLIP), and [VideoMAE](https://github.com/MCG-NJU/VideoMAE) for preprocessing. We thank the authors for releasing their code.

