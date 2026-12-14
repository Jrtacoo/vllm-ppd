"""Capture selected Phase13 model forwards with CUDA profiler API ranges.

NCU is launched with --profile-from-start off.  This worker brackets one
representative decode forward or an interferer prefill forward so NCU does not
profile the complete streaming workload.
"""
import json
import re
import time
from pathlib import Path

import torch
from vllm.v1.worker.gpu_worker import Worker


class ComputeProfileWorker(Worker):
    def load_model(self, *args, **kwargs):
        result = super().load_model(*args, **kwargs)
        self._p13_trial = None
        self._p13_capture_pending = False
        self._p13_capture_kind = None
        self._p13_capture_index = 0
        self._p13_baseline_captured = False
        self._p13_selection = None
        self._p13_records = []
        original = self.model_runner._model_forward

        def forward(*f_args, **f_kwargs):
            if not self._p13_capture_pending:
                return original(*f_args, **f_kwargs)
            record = dict(self._p13_selection, trial=self._p13_trial,
                          start_ns=time.perf_counter_ns())
            self._p13_capture_pending = False
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_push(
                f"P13_FORWARD|{record['trial']}|{record['kind']}|{record['index']}")
            torch.cuda.cudart().cudaProfilerStart()
            try:
                result = original(*f_args, **f_kwargs)
                torch.cuda.synchronize()
                return result
            finally:
                torch.cuda.cudart().cudaProfilerStop()
                torch.cuda.nvtx.range_pop()
                record['end_ns'] = time.perf_counter_ns()
                self._p13_records.append(record)

        self.model_runner._model_forward = forward
        return result

    def phase11_begin_capture(self, trial, enabled):
        # Keep the Phase11 client protocol; NCU selects its own precise forward
        # ranges below and does not use the client's broad trial capture.
        assert self._p13_trial is None
        self._p13_trial = trial
        self._p13_records = []
        self._p13_capture_index = 0
        self._p13_baseline_captured = False
        return dict(trial=trial, ncu_capture='targeted-forward')

    def phase11_end_capture(self, trial):
        assert trial == self._p13_trial
        torch.cuda.synchronize()
        path = Path('/evidence/worker') / (trial + '.json')
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as stream:
            json.dump(dict(trial=trial, ranges=self._p13_records), stream, indent=2)
        count = len(self._p13_records)
        self._p13_trial = None
        self._p13_capture_pending = False
        self._p13_capture_kind = None
        self._p13_selection = None
        return dict(trial=trial, captured_ranges=count, file=str(path))

    def execute_model(self, scheduler_output, *args, **kwargs):
        scheduled = dict(scheduler_output.num_scheduled_tokens)
        if self._p13_trial is not None and not self._p13_capture_pending:
            interferer = {key: value for key, value in scheduled.items()
                          if 'interferer' in str(key)}
            if interferer:
                # Full prefill can span more than one scheduler step; capture
                # each chunk separately, preserving its scheduled token count.
                self._p13_capture_index += 1
                self._p13_capture_kind = 'prefill'
                self._p13_capture_pending = True
                self._p13_selection = dict(
                    index=self._p13_capture_index, kind='prefill',
                    scheduled_tokens={str(k): int(v) for k, v in interferer.items()},
                    selected_ns=time.perf_counter_ns())
            elif '-baseline-' in self._p13_trial and not self._p13_baseline_captured:
                match = re.search(r'-b(\d+)-', self._p13_trial)
                expected = int(match.group(1)) if match else -1
                if (len(scheduled) == expected and scheduled
                        and all(int(value) == 1 for value in scheduled.values())):
                    self._p13_capture_index += 1
                    self._p13_capture_kind = 'decode'
                    self._p13_capture_pending = True
                    self._p13_baseline_captured = True
                    self._p13_selection = dict(
                        index=self._p13_capture_index, kind='decode',
                        scheduled_tokens={str(k): int(v) for k, v in scheduled.items()},
                        selected_ns=time.perf_counter_ns())
        return super().execute_model(scheduler_output, *args, **kwargs)
