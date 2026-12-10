from test_interactive_discovery_app import modules  # noqa: F401


def test_forecast_distinguishes_step_round_and_batch(modules):
    _,_,server,_=modules
    plan=["prepare","score","map","titles"]
    history=[{"prepare":5,"score":20,"map":8,"titles":10}]
    timing=server.ProgressForecast(history)
    timing.begin_round(1,3)
    timing.report(100,"Scoring documents · 2 questions × 30 documents",0,30,stage="score",plan=plan)
    op,eta=timing.report(104,"Scoring documents · 2 questions × 30 documents",10,30)
    assert op==8
    assert eta=={"step":8,"round":26,"batch":69}


def test_forecast_does_not_guess_later_steps_or_manual_review(modules):
    _,_,server,_=modules
    for history,manual in (([],False),([{"score":20,"titles":8}],True)):
        timing=server.ProgressForecast(history,manual_review=manual)
        timing.begin_round(0,2)
        timing.report(10,"Scoring documents",0,40,stage="score",plan=["score","titles"])
        _,eta=timing.report(12,"Scoring documents",10,40)
        assert eta=={"step":6,"round":None,"batch":None}


def test_finished_round_timings_feed_next_round(modules):
    _,_,server,_=modules
    timing=server.ProgressForecast()
    timing.begin_round(0,2)
    timing.report(10,"Scoring documents",0,20,stage="score",plan=["score","titles"])
    timing.report(18,"Inducing titles for 3 clusters · 0 complete",0,3,stage="titles",plan=["score","titles"])
    timing.finish_round(24)
    assert list(timing.history)==[{"score":8,"titles":6}]
    timing.begin_round(1,2)
    timing.report(30,"Scoring documents",0,20,stage="score",plan=["score","titles"])
    _,eta=timing.report(32,"Scoring documents",5,20)
    assert eta=={"step":6,"round":12,"batch":12}


def test_updates_with_moving_counts_keep_one_operation_clock(modules):
    _,_,server,_=modules
    timing=server.ProgressForecast()
    timing.report(10,"Inducing titles for 5 clusters · 0 complete",0,5,stage="titles",plan=["titles"])
    _,eta=timing.report(12,"Inducing titles for 5 clusters · 1 complete",1,5)
    assert eta["step"]==8


def test_step_snapshot_records_only_elapsed_completed_stages(modules):
    _, _, server, _ = modules
    timing = server.ProgressForecast()
    timing.report(10, "Preparing", None, None, stage="prepare", plan=["prepare","score","save"])
    timing.report(13, "Saving", None, None, stage="save")
    assert timing.durations == {"prepare": 3}
    timing.finish_stage(14)
    timing.finish_stage(20)
    assert timing.durations == {"prepare": 3, "save": 1}
    timing.begin_round(1,2)
    assert timing.durations == {}
