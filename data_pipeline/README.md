[← EgoSPARK](../README.md)

# Benchmark construction

Run the commands from the repository root, after the [setup](../README.md#setup) of the main README.

`data_pipeline/run_pipeline.sh` builds the evidence labels of one split by running the stage scripts in order.
The comments at the top of the script say what each script does.

| Stage | What it produces |
|---|---|
| 0. Questions and clips | the questions of the source datasets in one format, and one 15 fps clip per question |
| 1. Entities | hand and object tracks (HOI-DETR, SAM 2.1, duplicate removal, identity fix) and event boundaries (EfficientGEBD) |
| 2. Event units | a caption with hand / tool / target roles for each segment, merged into event units (MLLM) |
| 3. Key events | the event units the answer rests on (MLLM) |
| 4. Interactions | the caption of each key event parsed into hand / tool / target interactions (Qwen3.6-27B) |
| 5. Dependencies | causes / enables relations between the key events (MLLM) |
| labels | the label files: the interactions with their boxes and interaction tokens, and the dependencies (no model) |

The MLLM of stages 2, 3 and 5 is GPT-5.4-mini for the evaluation split and Qwen3.6-27B for the training split, as in
the paper. Stages 4 and 5 both read the key events of stage 3.

## External tools and data

1. **Main environment**: `requirements.txt` (see the [setup](../README.md#setup) of the main README).
2. **External tools.** Install each in its own environment, as its repository describes:
   - [HOI-DETR](https://github.com/AhmadDarKhalil/HOI-DETR) with its `epoch_5.pth` checkpoint.
     Copy `data_pipeline/stage1_entities/demo_video_keyframes.py` and `demo_video_eocbench.py` into `<HOI-DETR>/demo/`.
   - [SAM 2](https://github.com/facebookresearch/sam2) with the `sam2.1_hiera_large.pt` checkpoint.
   - [EfficientGEBD](https://github.com/Ziwei-Zheng/EfficientGEBD) with its released checkpoint (CSN backbone).
     Copy `data_pipeline/stage2_event_units/inference_single_video.py` into `<EfficientGEBD>/`.
   - [DINOv2](https://github.com/facebookresearch/dinov2) needs no setup: the main environment loads it through `torch.hub`.

   In the paths file, set the repositories and checkpoints (`hoidetr_repo`, `hoidetr_checkpoint`, `sam2_repo`,
   `sam2_checkpoint`, `efficientgebd_repo`, `gebd_checkpoint`). Also set the Python interpreter of each environment
   (`python_hoi_detr`, `python_sam2`, `python_efficientgebd`).
3. **Qwen3.6-27B** for stage 4, and for stages 2, 3 and 5 of the training split. The script starts the vLLM servers with
   `data_pipeline/stage2_event_units/vllm_server.sh`.
   - Prepare the checkpoint folder with the larger video pixel budget, as the comments of that file describe.
   - Set `VLLM_MODEL` (that folder) and `VLLM_MEDIA_ROOT` (a folder that contains every video).
4. **Data and outputs.** In the paths file, set:
   - the source datasets (`egotaskqa_root`, `procobject_root`, `egoplan_root`, `ego4d_root`, `epic_kitchens_root`,
     `egotempo_root`, `egoplan2_root`);
   - `ffmpeg_bin`;
   - the annotation files (`train_annotations`, `test_annotations_raw`);
   - the output roots (`train_gt_root`, `test_gt_root`).

## Run

```bash
export EGOSPARK_PATHS=$PWD/my_paths.yaml
export VLLM_MODEL=/path/to/models/Qwen3.6-27B-video192k VLLM_MEDIA_ROOT=/path/to/data
bash data_pipeline/run_pipeline.sh train      # training split, under train_gt_root
bash data_pipeline/run_pipeline.sh eval       # evaluation split, under test_gt_root
```

The settings are environment variables. Their defaults are at the top of the script:
- `TRACK_LANES`, `GEBD_LANES`: GPUs of stage 1.
- `PORTS`: vLLM ports, two GPUs per server.
- `LLM`: the MLLM of stages 2, 3 and 5. The default is `gpt-5.4-mini` for `eval`, through the OpenAI API (paid, needs
  `OPENAI_API_KEY`), and empty for `train`, which uses Qwen3.6-27B on the vLLM servers. `LLM=` runs the evaluation split
  with Qwen3.6-27B.
- `STEPS`: the stages to run, e.g. `STEPS="5 labels"`.
- `DRY_RUN=1`: print the commands without running them.

Every stage skips the outputs that already exist, so a stopped run continues with the same command.

**Outputs** under the split root:
- stage 3: `key_units/auto/`
- stage 4: `interaction_parse/`
- stage 5: `relations/qwen3.6-27b/auto/` (`relations/gpt-5.4-mini/auto/` for the evaluation split)
- labels: `stage4_inputs/` and `interaction_gt/`

For the training split, the script ends by printing the entries of the paths file that the SPARK-G training data needs.

**Notes**
- **Reruns differ from the released labels.** Stages 2, 3 and 5 sample from an LLM, so a rerun gives other labels than the
  released ones. The labels of the paper are the [Hugging Face data](https://huggingface.co/datasets/KU-AGI/EgoSPARK).
  Given the paper's outputs of stages 3-5, the labels step reproduces the paper's training labels byte for byte
  (`EVENT_TEXT=sentence` for the first 8k questions).
- **Evaluation split.** The script produces the automatic labels. The paper's evaluation labels were verified by human
  annotators, starting from these.
- **Training questions.** `build_train_annotations.py` builds the training questions of EgoTaskQA, ProcObject-10K and
  EgoPlan-IT. To label other questions, add them to the annotation file in the same record format, which is described in
  the docstring of that script.
- **Hugging Face files.** `data_pipeline/release/build_hf_jsonl.py` converts the labels of both splits into `train.jsonl`
  and `eval.jsonl`.
