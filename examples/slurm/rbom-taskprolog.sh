#!/bin/bash
# Cluster-wide, opt-out recording for administrators.
# slurm.conf:   TaskProlog=/etc/slurm/rbom-taskprolog.sh
# TaskProlog runs as the job user before every task; lines printed as
# "export NAME=value" are added to the task's environment, so the task can
# read its own $RBOM_RUN_ID. Recording never fails the task.
[ -n "$RBOM_DISABLE" ] && exit 0
export RBOM_STORE="${RBOM_STORE:-$SLURM_SUBMIT_DIR/.rbom}"
exec /usr/local/bin/rbom record --taskprolog --quiet 2>/dev/null || true
