#!/bin/bash
echo "Submitting evaluation jobs for Qwen 3.5 models..."
qsub scripts/eval_qwen35_distilled.pbs
qsub scripts/eval_qwen35_base.pbs
qsub scripts/eval_qwen35_instruct.pbs
echo "Jobs submitted. Check status with qstat."
