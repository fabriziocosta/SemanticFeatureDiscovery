"""Forecast nested job deadlines from measured work and completed rounds."""
import re
from statistics import median


_TERMINAL_OPERATIONS = {
    "score": ("Scoring documents",),
    "cluster": ("Cutting the tree into",),
    "map": ("Tuning the 2D map", "Optimising 2D layout"),
    "titles": ("Inducing titles for ",),
}


class ProgressForecast:
    def __init__(self, history=(), *, manual_review=False):
        self.history = list(history)[-4:]
        self.manual_review = manual_review
        self.begin_round(0,1)

    def begin_round(self, index, count):
        self.index,self.count = index,count
        self.plan = []
        self.stage = self.stage_start = self.operation = None
        self.operation_start = self.first_done = 0
        self.durations = {}

    def report(self, now, message, done, total, *, stage=None, plan=None):
        if plan is not None:
            self.plan=list(plan)
        if stage is not None and stage!=self.stage:
            self._close_stage(now)
            self.stage,self.stage_start=stage,now

        operation=(self.stage,re.sub(r"\d+(?:[.,]\d+)*","#",message),total)
        observed=done if done is not None else 0
        if operation!=self.operation or observed<self.first_done:
            self.operation,self.operation_start,self.first_done=operation,now,observed
        elapsed=now-self.operation_start
        advanced=observed-self.first_done
        rate_eta=None
        if total and done is not None and advanced>=1 and elapsed>=.5 and observed<total:
            rate_eta=elapsed*(total-observed)/advanced

        previous=self._typical(self.stage)
        measured_last=message.startswith(_TERMINAL_OPERATIONS.get(self.stage,()))
        past=now-self.stage_start if self.stage_start is not None else 0
        historical=previous-past if previous is not None and previous>past else None
        # A measured sub-operation is a lower bound until the rest of the step is known.
        step=rate_eta if measured_last and rate_eta is not None else historical
        if step is not None and rate_eta is not None:
            step=max(step,rate_eta)
        if self.manual_review or step is None or self.stage not in self.plan:
            return rate_eta,{"step":step,"round":None,"batch":None}

        later=self.plan[self.plan.index(self.stage)+1:]
        estimates=[self._typical(phase) for phase in later]
        round_eta=step+sum(estimates) if all(x is not None for x in estimates) else None
        batch_eta=round_eta
        if self.index+1<self.count:
            repeat=[self._typical(phase) for phase in self.plan if phase!="baseline"]
            batch_eta=(round_eta+sum(repeat)*(self.count-self.index-1)
                       if round_eta is not None and repeat and all(x is not None for x in repeat) else None)
        return rate_eta,{"step":step,"round":round_eta,"batch":batch_eta}

    def _close_stage(self, now):
        if self.stage is not None and self.stage_start is not None and now>=self.stage_start:
            self.durations[self.stage]=self.durations.get(self.stage,0)+now-self.stage_start
        self.stage_start=None

    def _typical(self, stage):
        measured=[sample[stage] for sample in self.history if stage in sample and sample[stage]>0]
        return median(measured) if measured else None

    def finish_stage(self, now):
        self._close_stage(now)

    def finish_round(self, now):
        self.finish_stage(now)
        if (not self.manual_review and self.stage and self.plan
                and all(phase in self.durations for phase in self.plan)):
            self.history=(*self.history[-3:],dict(self.durations))
