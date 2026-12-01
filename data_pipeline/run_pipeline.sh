#!/usr/bin/env bash
# Builds the evidence labels of one EgoSPARK split (stages 0-5) by running the scripts of data_pipeline/ in order.
#
#   bash data_pipeline/run_pipeline.sh train    # training split, written under train_gt_root
#   bash data_pipeline/run_pipeline.sh eval     # evaluation split, written under test_gt_root (automatic labels)
#
# Paths come from configs/paths.yaml, or from the copy named by EGOSPARK_PATHS. The settings below are environment
# variables, e.g. `STEPS="5 labels" PORTS="8004 8005" bash data_pipeline/run_pipeline.sh train`. Every step skips the
# outputs that already exist, so a stopped run continues with the same command.
#
# Stages and the scripts they run (paths below data_pipeline/):
#   0  Questions and clips
#      questions/build_train_annotations.py   training questions (EgoTaskQA, ProcObject-10K, EgoPlan-IT) in one record format
#      questions/build_test_annotations.py    evaluation questions, with an overlap check against the training questions
#      questions/prepare_train_videos.py      one 15 fps clip (at most 480 px high) per question clip, videos.json,
#                                             train_questions.json
#      questions/prepare_test_videos.py       the same for the evaluation split (test_questions.json)
#   1  Entity tracks and event boundaries (run_train_gt.py --stages track)
#      stage1_entities/demo_video_keyframes.py      HOI-DETR hands and objects on 3 fps keyframes (runs inside the HOI-DETR
#                                                   repository, with stage1_entities/demo_video_eocbench.py)
#      stage1_entities/track_hoi_sam2_v1.py         SAM 2.1 tracking seeded by the HOI-DETR boxes
#      stage1_entities/dedup_sam2_tracks_v2.py      removes duplicate tracks (helpers in dedup_sam2_tracks.py)
#      stage1_entities/identity_fix_sam2_tracks.py  splits tracks that drift to another object, links tracks of one object
#      stage2_event_units/inference_single_video.py EfficientGEBD event boundaries (runs inside the EfficientGEBD repository)
#      questions/egoplan_question_clips.py          training split: cuts the per-question EgoPlan windows out of the
#                                                   grouped clips, then GEBD runs on them
#   2  Event units (run_train_gt.py --stages caption final merge; Qwen3.6-27B on vLLM)
#      stage2_event_units/vllm_server.sh            starts the vLLM servers (START_VLLM=1)
#      stage2_event_units/caption_segments_with_tracks.py  one caption per GEBD segment, with hand / tool / target roles
#      stage2_event_units/caption_merge_judge.py    finds the neighbouring captions that describe one action
#      stage2_event_units/build_merged_units.py     merges them into event units (caption rule: gt_v2/finalize_units.py)
#   3  Key events (run_train_gt.py --stages key)
#      stage3_key_events/select_key_units.py        the event units the answer rests on
#   4  Interactions (reads the stage-3 key events)
#      stage4_interactions/g1_parse.py              key-event captions -> interactions with hand / tool / target track ids
#                                                   (Qwen3.6-27B, prompt in interaction_prompt.py)
#   5  Dependencies (reads the stage-3 key events, not the output of stage 4)
#      stage5_dependencies/build_relations.py       causes / enables between the key events of each question
#   labels  The label files, from the outputs of stages 1-5 (no model)
#      stage4_interactions/build_stage4_inputs.py   events with their input-frame tokens and SAM 2.1 boxes, event text and
#                                                   the stage-5 dependencies
#      stage4_interactions/g1_gt.py                 applies the stage-4 rules to the parsed interactions: removes the key
#                                                   events without a complete interaction, marks the interaction tokens
#                                                   (a target box overlapping a hand or tool box) -> interaction_gt/<qid>.json
#   Shared: inference/{utils,frame_reader,common}.py (frame sampling, vLLM requests), stage3_key_events/openai_compat.py
#   (the OpenAI API instead of vLLM for --model gpt-...), src/data/video.py (the 4 fps input-frame grid), config.sh (the stage
#   settings as shell variables, for running a stage by hand).
#   Not run here: release/build_hf_jsonl.py and release/hf_features.py write train.jsonl / eval.jsonl from the labels.
set -euo pipefail

SPLIT=${1:-}
case $SPLIT in train|eval) ;; *) echo "usage: $0 train|eval" >&2; exit 1 ;; esac

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(dirname "$HERE")
PY=${PY:-python}                          # Python of the main environment (requirements.txt)
cfg() { "$PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); from egospark_paths import path; print(path(sys.argv[2]))' "$REPO" "$1"; }

# ---- settings ----
STEPS=${STEPS:-"0 1 2 3 4 5 labels"}      # stages to run (always in this order)
TRACK_LANES=${TRACK_LANES:-"0 0 1 1"}     # stage 1: one GPU id per tracking lane (HOI-DETR -> SAM 2.1 -> dedup -> identity fix)
GEBD_LANES=${GEBD_LANES:-"2"}             # stage 1: one GPU id per EfficientGEBD lane
if [[ $SPLIT == eval ]]; then LLM=${LLM-gpt-5.4-mini}; else LLM=${LLM-}; fi
                                          # stages 2, 3 and 5: gpt-5.4-mini = the OpenAI API (paid, OPENAI_API_KEY), empty =
                                          #    Qwen3.6-27B on the vLLM servers. Default as in the paper: gpt-5.4-mini for eval,
                                          #    Qwen3.6-27B for train (`LLM= bash ... eval` for Qwen3.6-27B). Stage 4: Qwen3.6-27B.
PORTS=${PORTS:-"8004 8005 8006 8007"}     # vLLM ports (vllm_server.sh: 8004 on GPUs 0,1, 8005 on 2,3, 8006 on 4,5, 8007 on 6,7)
START_VLLM=${START_VLLM:-1}               # 1: start the servers of PORTS before the first stage that uses them (set VLLM_MODEL
                                          #    and VLLM_MEDIA_ROOT, see vllm_server.sh); 0: they are already running. They keep
                                          #    running after this script.
KEY_SEEDS=${KEY_SEEDS:-1}                 # stage 3: replies per question (1: as for the paper's training labels; 3: majority vote)
QIDS=${QIDS:-}                            # stage 4, labels: json list of question ids (default: every question with key units)
EVENT_TEXT=${EVENT_TEXT:-caption}         # labels: event description = the key-unit caption (caption) or its first sentence
                                          #    without track ids (sentence); the paper's training labels use caption, except
                                          #    the first 8k questions, which use sentence
DRY_RUN=${DRY_RUN:-0}                     # 1: print the commands only

# ---- layout under the split root ----
if [[ $SPLIT == train ]]; then
    ROOT=${ROOT:-$(cfg train_gt_root)}
    VJ=$ROOT/videos_stage2.json               # after the EgoPlan windows of stage 1
    QJ=$ROOT/train_questions_stage2.json
else
    ROOT=${ROOT:-$(cfg test_gt_root)}
    VJ=$ROOT/videos.json
    QJ=$ROOT/test_questions.json
fi
TRACKS=$ROOT/sam2_v1_hungarian_iou_mnon_qr_iou0p75_dedup_v2_idfix   # SAM 2.1 tracks after dedup + identity fix
KEY=$ROOT/key_units/auto                  # stage 3: <qid>_key_units.json
REL=$ROOT/relations/${LLM:-qwen3.6-27b}    # stage 5: auto/<qid>_relations.json
PARSE=$ROOT/interaction_parse             # stage 4: the parsed interactions, <qid>.json
S4=$ROOT/stage4_inputs                    # labels: the inputs of g1_gt.py (labels/, fulltrace.jsonl), stage2.jsonl, ftaux/
GT=$ROOT/interaction_gt                   # labels: <qid>.json
URLS=(); for p in $PORTS; do URLS+=("http://localhost:$p/v1"); done
LLM_ARGS=(); REL_ARGS=()                  # stages 2-3 (run_train_gt.py) and stage 5 (build_relations.py)
[[ -z $LLM ]] || { LLM_ARGS=(--llm_model "$LLM"); REL_ARGS=(--model "$LLM" --yes); }
export VLLM_LOG_DIR=${VLLM_LOG_DIR:-$ROOT/logs}

say() { echo "[$(date '+%F %T')] $*"; }
run() { echo "+ $*"; [[ $DRY_RUN == 1 ]] || "$@"; }
has() { [[ " $STEPS " == *" $1 "* ]]; }
warn() { say "WARNING: $* (see $ROOT/logs)"; }
[[ $DRY_RUN == 1 ]] || mkdir -p "$ROOT/logs"
say "split $SPLIT, root $ROOT, stages $STEPS, stages 2/3/5 model ${LLM:-Qwen3.6-27B (vLLM)}"

if has 0; then
    say "stage 0: questions and clips"
    if [[ $SPLIT == train ]]; then
        ANN=$(dirname "$(cfg train_annotations)")/train_annotations.json
        [[ -f $ANN ]] || run "$PY" "$HERE/questions/build_train_annotations.py" --extended --out_dir "$(dirname "$ANN")"
        run "$PY" "$HERE/questions/prepare_train_videos.py" --root "$ROOT" --annotations "$ANN"
    else
        ANN=$(dirname "$(cfg test_annotations_raw)")/test_annotations.json
        [[ -f $ANN ]] || run "$PY" "$HERE/questions/build_test_annotations.py" --out_dir "$(dirname "$ANN")"
        run "$PY" "$HERE/questions/prepare_test_videos.py" --root "$ROOT" --annotations "$ANN"
    fi
fi

if has 1; then
    say "stage 1: entity tracks and event boundaries"
    run "$PY" "$HERE/run_train_gt.py" --root "$ROOT" --stages track --track_lanes $TRACK_LANES --gebd_lanes $GEBD_LANES \
        || warn "stage 1 failed for some videos"
    if [[ $SPLIT == train ]]; then
        run "$PY" "$HERE/questions/egoplan_question_clips.py" --root "$ROOT" \
            --videos_json "$ROOT/videos.json" --questions_json "$ROOT/train_questions.json" \
            --out_videos_json "$VJ" --out_questions_json "$QJ"
        run "$PY" "$HERE/run_train_gt.py" --root "$ROOT" --stages gebd --gebd_lanes $GEBD_LANES \
            --videos_json "$VJ" --questions_json "$QJ" || warn "GEBD failed for some EgoPlan windows"
    fi
fi

VLLM_UP=0
vllm_up() {                               # starts the vLLM servers once, before the first stage that uses them
    [[ $START_VLLM == 1 && $VLLM_UP == 0 ]] || return 0
    say "vLLM servers on ports $PORTS"
    run bash "$HERE/stage2_event_units/vllm_server.sh" $PORTS
    VLLM_UP=1
}

if has 2; then
    say "stage 2: event units"
    [[ -n $LLM ]] || vllm_up
    run "$PY" "$HERE/run_train_gt.py" --root "$ROOT" --stages caption final merge --ports $PORTS "${LLM_ARGS[@]}" \
        --videos_json "$VJ" --questions_json "$QJ" || warn "stage 2 failed for some videos"
fi

if has 3; then
    say "stage 3: key events"
    [[ -n $LLM ]] || vllm_up
    run "$PY" "$HERE/run_train_gt.py" --root "$ROOT" --stages key --ports $PORTS "${LLM_ARGS[@]}" --key_num_seeds "$KEY_SEEDS" \
        --videos_json "$VJ" --questions_json "$QJ" || warn "stage 3 failed for some questions"
fi

Q4=${QIDS:-$ROOT/stage4_qids.json}       # the questions of stage 4 and of the labels
if [[ -z $QIDS ]] && { has 4 || has labels; }; then   # every question with key units
    run "$PY" -c 'import json, os, sys; q, k, o = sys.argv[1:]
ids = [r["question_id"] for r in json.load(open(q)) if os.path.exists(os.path.join(k, r["question_id"] + "_key_units.json"))]
json.dump(ids, open(o, "w")); print(len(ids), "questions with key units ->", o)' "$QJ" "$KEY" "$Q4"
fi

if has 4; then
    say "stage 4: interactions"
    vllm_up
    run env G1_KU="$KEY/{}_key_units.json" "$PY" "$HERE/stage4_interactions/g1_parse.py" "${URLS[0]}" "$PARSE" "$Q4"
fi

if has 5; then
    say "stage 5: dependencies"
    [[ -n $LLM ]] || vllm_up
    run "$PY" "$HERE/stage5_dependencies/build_relations.py" --questions_file "$QJ" --key_units_dir "$KEY" \
        --videos_dir "$ROOT/videos" --out_dir "$REL" --skip_missing_key --base_urls "${URLS[@]}" "${REL_ARGS[@]}"
fi

if has labels; then
    say "labels: interaction and dependency labels"
    if [[ -f $S4/summary.json ]]; then  # build_stage4_inputs.py writes into a new directory only
        say "label inputs exist in $S4 (delete the folder to rebuild them)"
    else
        run "$PY" "$HERE/stage4_interactions/build_stage4_inputs.py" --qids "$Q4" --out_dir "$S4" --root "$ROOT" \
            --questions "$QJ" --key_units_dir "$KEY" --tracks_dir "$TRACKS" --relations_dir "$REL/auto" --event_text "$EVENT_TEXT"
    fi
    run env G1_LAB="$S4/labels/{}.json" G1_FT="$S4/fulltrace.jsonl" G1_TR="$TRACKS/{}_sam2_tracks.json" \
        "$PY" "$HERE/stage4_interactions/g1_gt.py" "$PARSE" "$GT" "$Q4"
fi

say "done"
if [[ $SPLIT == train ]] && has labels; then
    cat <<EOF
Entries of the paths file for the SPARK-G training data (spark_g/data/freeze.py):
  train_gt_root: $ROOT
  train_tracks_dir: $TRACKS
  train_key_units_dir: $KEY
  train_relations_dir: $REL/auto
  aux_labels_dir: $S4/labels
  fulltrace_rows: $S4/fulltrace.jsonl
  stage2_rows: $S4/stage2.jsonl
  ftaux_dir: $S4/ftaux
  train_token_gt_dir: $GT
EOF
fi
