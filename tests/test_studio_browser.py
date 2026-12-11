"""Browser regression tests; optional Playwright and Chrome/Chromium."""
import json
import os
from pathlib import Path
import shutil
import threading

import pytest

from test_interactive_discovery_app import modules  # noqa: F401


@pytest.fixture
def studio_browser(tmp_path, modules):
    playwright=pytest.importorskip("playwright.sync_api")
    _, _, server, _=modules
    http=server.ThreadingHTTPServer(("127.0.0.1",0),server.Handler)
    http.studio=server.Studio(tmp_path/"studio")
    thread=threading.Thread(target=http.serve_forever,daemon=True)
    thread.start()
    try:
        with playwright.sync_playwright() as pw:
            executable=(os.getenv("SFD_CHROME_PATH") or shutil.which("google-chrome") or
                        shutil.which("chromium") or shutil.which("chromium-browser"))
            mac_chrome=Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
            if not executable and mac_chrome.is_file():
                executable=str(mac_chrome)
            if not executable and not Path(pw.chromium.executable_path).is_file():
                pytest.skip("Install Chromium with Playwright or set SFD_CHROME_PATH.")
            browser=pw.chromium.launch(executable_path=executable,headless=True)
            try:
                yield browser.new_page(),http.studio,f"http://127.0.0.1:{http.server_port}"
            finally:
                browser.close()
    finally:
        http.shutdown()
        http.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize("scenario",["switch","reopen","refresh","selection"])
def test_late_workspace_response_cannot_steal_current_state(studio_browser,scenario):
    page,studio,url=studio_browser
    first=studio.new("First dataset",[{}],[])["id"]
    second=studio.new("Second dataset",[{},{}],[])["id"]
    page.goto(f"{url}/?workspace={first}")
    page.wait_for_function("(id) => key === id && !document.getElementById('studio').hidden",arg=first)
    page.wait_for_function("document.getElementById('top-summary').textContent.startsWith('1 documents')")
    # Delay a real response after receipt, so the test is independent of the
    # server speed. Give the late response a distinctive count and name.
    result=page.evaluate("""async ([first,second,scenario]) => {
        const fetchNormally=window.fetch;
        let release, markStarted;
        const pause=new Promise(resolve=>release=resolve);
        const started=new Promise(resolve=>markStarted=resolve);
        let delayed=false;
        window.fetch=async (...args)=>{
          if(delayed||args[0]!=='/api/workspaces/'+first)return fetchNormally(...args);
          delayed=true;
          const response=await fetchNormally(...args);
          const stale={...await response.json(),name:'Stale payload',count:999};
          markStarted();
          await pause;
          return new Response(JSON.stringify(stale));
        };
        try{
          const late=scenario==='selection'?selectWorkspace(first):refresh();
          await started;
          if(scenario==='refresh')await refresh();
          else await selectWorkspace(scenario==='reopen'?first:second);
          release();
          await late;
          return {key,id:state.id,count:state.count,label:document.getElementById('top-summary').textContent};
        }finally{
          release();
          window.fetch=fetchNormally;
        }
    }""",[first,second,scenario])
    expected=(first,1) if scenario in {"refresh","reopen"} else (second,2)
    assert (result["key"],result["count"])==expected
    assert result["id"]==result["key"]
    assert "999" not in result["label"]


@pytest.mark.parametrize("width",[390,740,1440])
def test_setup_selectors_match_browse(studio_browser,width):
    page,_,url=studio_browser
    page.set_viewport_size({"width":width,"height":900})
    page.goto(url)
    page.wait_for_function("document.getElementById('model-note').children.length > 0")
    boxes=lambda *ids: [page.locator("#"+name).bounding_box() for name in ids]
    brand=page.locator(".brand")
    assert brand.get_attribute("data-icon") is None
    title=brand.bounding_box()
    assert title["x"]+title["width"]/2==pytest.approx(width/2,abs=1)
    browse,previous,location,tier=boxes("browse-dataset","workspace","run-location","tier")
    assert page.get_by_role("button",name="1. Select Dataset").is_visible()
    assert page.get_by_role("combobox",name="2. New or Previous").is_visible()
    assert page.locator(".setup-run").evaluate("(el) => getComputedStyle(el,'::before').content") not in {"none",'""'}
    assert browse["height"]>=36
    assert all(box["height"]==pytest.approx(browse["height"]) for box in (previous,location,tier))
    assert browse["y"]==pytest.approx(previous["y"])
    assert location["y"]==pytest.approx(tier["y"])
    assert browse["y"]>location["y"]+location["height"]
    assert location["x"]==pytest.approx(browse["x"])
    assert tier["x"]==pytest.approx(previous["x"])
    assert location["width"]==pytest.approx(browse["width"])
    assert tier["width"]==pytest.approx(previous["width"])
    page.locator("#tier").select_option("accurate")
    assert "embeddinggemma-2:740m" in page.locator("#model-note").inner_text()
    model,=boxes("model-note")
    panel=page.locator(".setup-model-summary").bounding_box()
    assert page.locator("#model-note dt").all_text_contents()==["Questions:","Decisions:","Embeddings:"]
    assert model["width"]<panel["width"]
    assert model["x"]+model["width"]/2==pytest.approx(panel["x"]+panel["width"]/2,abs=1)
    assert panel["x"]==pytest.approx(location["x"])
    assert panel["x"]+panel["width"]==pytest.approx(tier["x"]+tier["width"])
    assert page.locator(".setup-model-summary").evaluate("(el) => getComputedStyle(el).backgroundColor")=="rgb(241, 243, 245)"
    page.locator("#run-location").select_option("online")
    page.locator("#api-credentials summary").click()
    provider,key_source=boxes("online-provider","key-source")
    assert provider["height"]==pytest.approx(browse["height"])
    assert key_source["height"]==pytest.approx(browse["height"])
    assert provider["y"]>boxes("tier")[0]["y"]+tier["height"]
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
    for heading in (".setup-model-card > summary","#source-title"):
        assert page.locator(heading).evaluate("(el) => getComputedStyle(el).backgroundColor") == page.locator(
            "#corpus-display-heading"
        ).evaluate("(el) => getComputedStyle(el).backgroundColor")
    page.locator(".setup-model-card > summary").click()
    assert page.locator("#run-location").is_hidden()
    assert page.locator("#browse-dataset").is_visible()


def test_previous_runs_are_dated_and_new_run_starts_clean(studio_browser):
    page, studio, url=studio_browser
    old=studio.new("Saved corpus",[{"text":"One document"}],[])
    old["next_questions"]={"old":{"id":"old","origin":"manual question","status":"ready"}}
    studio.path(old["id"]).joinpath("state.json").write_text(json.dumps(old))
    page.goto(f"{url}/?workspace={old['id']}")
    page.wait_for_function("(id) => key === id && !document.getElementById('studio').hidden",arg=old["id"])
    page.wait_for_function("document.getElementById('top-summary').textContent === '1 documents'")
    page.evaluate("""() => renderJob({
        status:'running',phase:'Scoring documents · 8 questions × 313 documents',
        phase_count:8,phase_index:3,phases_done:2,done:24,total:313
    })""")
    assert page.locator("#phase-position").text_content()=="Step 3 of 8"
    assert page.locator("#phase-operation").text_content()=="Scoring documents · 8 questions × 313 documents"
    page.evaluate("""() => {
        renderJob({status:'complete',phase:'Round 5 complete',elapsed:267});
        notify('Opened existing dataset workspace.');
    }""")
    assert page.locator("#job").is_visible()
    assert page.locator("#notice").is_visible()
    title=page.locator(".brand").bounding_box()
    setup=page.locator("#open-setup").bounding_box()
    assert setup["x"]>=title["x"]+title["width"]
    assert title["x"]+title["width"]/2==pytest.approx(page.viewport_size["width"]/2,abs=1)
    page.locator("#open-setup").click()
    assert page.locator("#job").is_hidden()
    assert page.locator("#notice").is_hidden()
    page.evaluate("notify('Could not open that dataset.', true)")
    assert page.locator("#notice").is_visible()
    assert page.get_by_text("Start with a collection.").count()==0
    option=page.locator(f'#workspace option[value="{old["id"]}"]')
    expected=page.evaluate("created => runTimestamp.format(new Date(created * 1000))",old["created"])
    assert option.text_content()==f"{expected} · Saved corpus · 1"
    page.locator("#workspace").select_option("new-run")
    page.wait_for_function("(id) => key && key !== id && !document.getElementById('studio').hidden",arg=old["id"])
    fresh_id=page.evaluate("key")
    fresh=studio.state(fresh_id)
    assert fresh["frames"]==[] and fresh["review"] is None and not fresh.get("next_questions")
    assert fresh["job"]["status"]=="idle"
    assert studio.docs(fresh_id)==studio.docs(old["id"])
    assert studio.state(old["id"])==old
    page.locator("#open-setup").click()
    page.locator("#workspace").select_option(old["id"])
    page.wait_for_function("(id) => key === id && !document.getElementById('studio').hidden",arg=old["id"])


def test_run_menu_requires_dataset(studio_browser):
    page,studio,url=studio_browser
    studio.new("Saved corpus",[{"text":"One document"}],[])
    page.goto(url)
    assert page.locator("#workspace").is_disabled()
    assert page.locator("#workspace option").all_text_contents()==["2. New or Previous"]
    assert page.locator("#browse-dataset").is_visible()


@pytest.mark.parametrize("choice",["fresh","resume"])
def test_browse_then_choose_what_to_do_with_selected_dataset(studio_browser,tmp_path,choice):
    page,studio,url=studio_browser
    other=tmp_path/"another source"/"Selected corpus"
    other.mkdir(parents=True)
    (other/"doc.txt").write_text("The selected document.")
    corpus=tmp_path/"Selected corpus"
    corpus.mkdir()
    (corpus/"doc.txt").write_text("The selected document.")
    if choice=="resume":
        for folder in (other,corpus):
            (folder/"metadata.csv").write_text("path,label\ndoc.txt,Fable\n")
    first,_=studio.open_dataset(str(other))
    old,_=studio.open_dataset(str(corpus))
    another=studio.new_run(old["id"])
    page.goto(f"{url}/?workspace={first['id']}")
    page.locator("#open-setup").click()
    with page.expect_request(lambda r:r.url.endswith("/api/dataset/browse")) as initial:
        page.locator("#browse-dataset").click()
    assert initial.value.post_data_json=={"path":"~/Downloads"}
    page.locator("#picker-open-folder").wait_for()
    page.wait_for_function("!document.getElementById('picker-open-folder').disabled")
    page.locator("#picker-path").fill(str(corpus))
    page.locator("#picker-open-folder").click()
    page.wait_for_function("document.getElementById('setup-dataset-name').textContent === 'Selected corpus'")
    assert page.locator("#setup").is_visible()
    assert page.locator("#studio").is_hidden()
    background="(el) => getComputedStyle(el).backgroundColor"
    note=page.locator("#resume-note")
    assert note.evaluate(background)==page.locator(".setup-model-summary").evaluate(background)
    assert page.locator("#setup-dataset-count").text_content()=="1"
    visible_keys=note.locator("dt:visible").all_text_contents()
    assert visible_keys==["Name:","Num documents:"]+(["Num classes:"] if choice=="resume" else [])
    if choice=="resume":
        assert page.locator("#setup-dataset-classes").text_content()=="1"
        assert page.locator("#setup-dataset-classes").bounding_box()["y"]>page.locator("#setup-dataset-count").bounding_box()["y"]
    name,count=[page.locator("#"+id).bounding_box() for id in ("setup-dataset-name","setup-dataset-count")]
    assert count["y"]>=name["y"]+name["height"]
    assert count["x"]==pytest.approx(name["x"])
    model_value=page.locator("#model-note dd").first.bounding_box()
    assert model_value["x"]==pytest.approx(name["x"],abs=1)
    assert note.locator("dt").first.evaluate("(el) => getComputedStyle(el).textAlign")=="right"
    assert note.locator("dd").first.evaluate("(el) => getComputedStyle(el).textAlign")=="left"
    assert note.evaluate("""el => {
        const copy=el.firstElementChild.getBoundingClientRect(), box=el.getBoundingClientRect();
        return Math.abs(copy.x+copy.width/2-box.x-box.width/2)<1;
    }""")
    for summary in (note,page.locator(".setup-model-summary")):
        assert summary.locator("dt").first.evaluate("(el) => getComputedStyle(el).fontWeight")=="700"
        assert summary.locator("dd").first.evaluate("(el) => getComputedStyle(el).fontWeight")=="350"
        assert summary.locator("dd").first.evaluate("(el) => getComputedStyle(el).color")=="rgb(0, 0, 0)"
    page.wait_for_function("!document.getElementById('workspace').disabled")
    options=page.locator("#workspace option").evaluate_all("(options) => options.map(o => o.value)")
    assert options==["","new-run",another["id"],old["id"]]
    page.locator("#workspace").select_option("new-run" if choice=="fresh" else old["id"])
    page.wait_for_function("!document.getElementById('studio').hidden")
    active_id=page.evaluate("key")
    assert active_id!=first["id"]
    assert (active_id!=old["id"])==(choice=="fresh")
    assert studio.docs(active_id)==studio.docs(old["id"])
    assert studio.state(old["id"])==old


@pytest.mark.parametrize("width",[390,1440])
def test_document_reader_groups_metadata_without_changing_document_text(studio_browser,width):
    page,studio,url=studio_browser
    run=studio.new("Test corpus",[{"text":"A short document."}],[])
    page.set_viewport_size({"width":width,"height":900})
    page.goto(f"{url}/?workspace={run['id']}")
    page.locator("#studio").wait_for()
    assert page.locator("#doc-meta").is_hidden()
    page.route("**/doc?*",lambda route:route.fulfill(json={
        "id":"train/fables/228-the-fishermen.txt","title":"The Fishermen","words":128,"text":"The Fishermen\n\nA short document.",
        "label":"Fables" if "row=0&" in route.request.url else None
    }))
    page.evaluate("""async () => {
        clusterByRound.set(1,new Map([[0,'Fables of Fishermen and Moral Lessons']]));
        await loadDocument(0,1);
    }""")
    assert page.locator("#doc-meta").is_visible()
    assert page.locator("#doc-cluster").text_content()=="Fables of Fishermen and Moral Lessons"
    assert page.locator("#doc-title").text_content()=="228-the-fishermen.txt"
    assert page.locator("#doc-word-count").text_content()=="128"
    assert page.locator("#doc-title").get_attribute("title")=="train/fables/228-the-fishermen.txt"
    assert page.locator("#doc-meta dt:visible").all_text_contents()==["Cluster:","Label:","File:","Words:"]
    assert page.locator("#doc-label").text_content()=="Fables"
    assert page.locator("#doc-meta dt").first.evaluate("el => getComputedStyle(el).textAlign")=="right"
    assert page.locator("#doc-meta dd").first.evaluate("el => getComputedStyle(el).fontWeight")=="350"
    label=page.locator("#doc-meta dt").first.bounding_box()
    value=page.locator("#doc-title").bounding_box()
    assert label["width"]<value["width"]
    assert value["x"]>label["x"]+label["width"]
    assert page.locator("#doc-text").text_content()=="The Fishermen\n\nA short document."
    page.evaluate("loadDocument(1,1)")
    assert page.locator("#doc-label-key").is_hidden()
    assert page.locator("#doc-label").is_hidden()
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
    page.evaluate("clearDocument()")
    assert page.locator("#doc-meta").is_hidden()
    assert page.locator("#reader-empty").is_visible()


@pytest.mark.parametrize("width",[390,1440])
def test_progress_info_explains_live_round_phase_and_step(studio_browser,width):
    page,studio,url=studio_browser
    run=studio.new("Test corpus",[{"text":"A short document."}],[])
    page.set_viewport_size({"width":width,"height":900})
    page.goto(f"{url}/?workspace={run['id']}")
    page.wait_for_function("document.getElementById('top-summary').textContent === '1 documents'")
    job=dict(status="running",action="advance",discovery_round=6,round_count=3,round_index=2,
             phase_key="score",phase_index=4,phase_count=8,phases_done=3,done=24,total=313,
             phase_plan=["baseline","prepare","questions","score","cluster","map","save","titles"],
             phase="Scoring documents · 8 questions × 313 documents",elapsed=42,
             phase_durations={"baseline":0.5,"prepare":3,"questions":35})
    start=page.evaluate("Date.now()/1000")
    job["finish_estimates"]={scope:start+seconds for scope,seconds in {"batch":172800,"round":7200,"step":600}.items()}
    page.evaluate("job => renderJob(job)",job)
    position=page.locator("#phase-position")
    operation=page.locator("#phase-operation")
    assert position.text_content()=="Round 2 of 3 · Step 4 of 8"
    assert operation.text_content()=="Scoring documents · 8 questions × 313 documents"
    pos,op=position.bounding_box(),operation.bounding_box()
    if width==390:
        assert op["y"]>=pos["y"]+pos["height"]
    else:
        assert op["y"]==pytest.approx(pos["y"],abs=1)
        assert op["x"]>pos["x"]+pos["width"]
    info=page.get_by_role("button",name="Explain progress")
    glyph=info.locator("svg text")
    assert glyph.text_content()=="i"
    assert glyph.evaluate("el => getComputedStyle(el).fontStyle")=="italic"
    assert glyph.evaluate("el => getComputedStyle(el).fontFamily").startswith("Georgia")
    dismiss=page.get_by_role("button",name="Cancel run")
    i,x=info.bounding_box(),dismiss.bounding_box()
    assert i["x"]==pytest.approx(x["x"],abs=1)
    assert i["y"]<x["y"]
    assert i["x"]+i["width"]<=width
    info.click()
    dialog=page.get_by_role("dialog",name="Progress explained")
    assert dialog.is_visible()
    assert dialog.locator("h3").all_text_contents()==[
        "Discovery run · Round 6 · 2 of 3 in this batch · Phase 1 of 2","What to expect"
    ]
    assert dialog.locator(".job-overview-badge").text_content()=="Step 4 of 8"
    phases=dialog.locator(".job-phase")
    steps=dialog.locator(".job-step")
    assert steps.count()==8
    assert phases.locator("h4").all_text_contents()==[
        "Phase 1 of 2 Discover and score","Phase 2 of 2 Build and publish the map"
    ]
    assert [t.split(" ",2)[-1] for t in steps.locator("h5").all_text_contents()]==[
        "Baseline","Prepare analysis","Discover questions","Score documents","Update clusters","Draw the map","Save results","Name clusters"
    ]
    assert dialog.locator(".job-step.is-current h5").text_content()=="Step 4 Score documents"
    assert steps.locator(".job-step-duration").all_text_contents()==["Took <1s","Took 3s","Took 35s"]
    assert steps.first.locator(".job-step-status").text_content()=="Completed"
    assert steps.last.locator(".job-step-status").text_content()=="Upcoming"
    first,second=phases.first.bounding_box(),phases.last.bounding_box()
    if width==1440:
        assert second["y"]==pytest.approx(first["y"],abs=1)
        assert second["x"]>first["x"]+first["width"]
    else:
        assert second["y"]>first["y"]+first["height"]
    operation_text=dialog.locator("div.job-operation")
    assert operation_text.text_content()=="Scoring documents · 8 questions × 313 documents · 24 of 313 complete."
    assert operation_text.evaluate("el => getComputedStyle(el).backgroundColor")=="rgb(243, 246, 250)"
    assert "Elapsed: 42s" in dialog.locator(".job-estimates").inner_text()
    rows=dialog.locator(".job-estimate").all_text_contents()
    assert len(rows)==3 and all(" finishes " in row for row in rows)
    assert "2 days" in rows[0] and "2 hr" in rows[1] and "10 min" in rows[2]
    assert [row.split(":")[0] for row in rows]==["Batch ETA","Round ETA","Step ETA"]
    box=dialog.bounding_box()
    assert box["x"]+box["width"]/2==pytest.approx(width/2,abs=1)
    page.evaluate("job => renderJob(job)",{**job,"done":48})
    assert "48 of 313 complete" in dialog.inner_text()
    page.evaluate("job => renderJob(job)",{**job,"phase_key":"cluster","phase_index":5,"round_index":3,"discovery_round":7,
                                           "phase":"Updating clusters","phases_done":4,"phase_durations":{"score":42}})
    assert "Round 7" in dialog.locator("h3").first.text_content()
    assert dialog.locator(".job-step.is-current h5").text_content()=="Step 5 Update clusters"
    assert phases.last.locator(".job-step-status").first.text_content()=="In progress"
    close=dialog.get_by_role("button",name="Close")
    assert close.get_attribute("data-icon")=="x-lg"
    assert close.evaluate("el => getComputedStyle(el, '::before').content !== 'none'")
    dialog.get_by_role("heading",name="What to expect").click()
    assert dialog.is_visible()
    page.mouse.click(1,1)
    assert dialog.is_hidden()
    assert info.evaluate("el => document.activeElement === el")
    info.click()
    close.click()
    assert dialog.is_hidden()
    info.click()
    page.keyboard.press("Escape")
    assert dialog.is_hidden()
    assert info.evaluate("el => document.activeElement === el")


def test_new_run_opens_with_imste_dataset_preview(studio_browser, modules, monkeypatch):
    page,studio,url=studio_browser
    _,engine,server,_=modules
    docs=[{"text":text,"label":label,"id":str(i),"title":text,"words":len(text.split())}
          for i,(text,label) in enumerate([("orchard fruit trees","A"),("gardens flowers bloom","A"),
                                           ("ocean coastal waves","B"),("river water streams","B")])]
    old=studio.new("Labeled corpus",docs,[])
    monkeypatch.setattr(server,"model_suite",lambda _:pytest.fail("Preview must not call a model"))
    calls=[]
    real_layout=engine.layout
    def layout(x,options,n,seed,progress):
        calls.append((options["method"],n))
        return real_layout(x,{**options,"n_epochs":3},n,seed,progress)
    monkeypatch.setattr(engine,"layout",layout)
    page.goto(f"{url}/?workspace={old['id']}")
    page.locator("#open-setup").click()
    page.locator("#workspace").select_option("new-run")
    page.wait_for_function("state?.frames[0]?.lexical_preview && state.job.status==='complete'")
    assert page.locator("#frame option").text_content()=="TF-IDF preview"
    assert page.locator("#colors").input_value()=="label"
    assert page.locator(".class-count-list strong").all_text_contents()==["2 / 2","2 / 2"]
    assert page.locator("#plot .main-svg").count()>0
    assert calls==[("imste",2)]
    assert not studio.state(old["id"])["frames"]


def test_imste_epoch_fields_accept_thousands(studio_browser):
    page,studio,url=studio_browser
    run=studio.new("Example corpus", [{"text":"A document."}], [])
    page.goto(f"{url}/?workspace={run['id']}")
    page.locator("#display-settings summary").click()
    page.locator("#analysis-panel summary").click()
    for section, count in (("display", "5000"), ("analysis", "10000")):
        field=page.locator(f"#{section}-n_epochs")
        assert field.is_visible()
        assert field.get_attribute("max") is None
        field.fill("0")
        assert not field.evaluate("el => el.checkValidity()")
        field.fill(count)
        assert field.evaluate("el => el.checkValidity()")
        assert page.evaluate("section => payload()[section].n_epochs", section) == int(count)


def test_class_question_dialog_uses_requested_count(studio_browser):
    page,studio,url=studio_browser
    run=studio.new("Labeled corpus",[{"text":"A short document.","label":c} for c in ("A","B")],[])
    page.goto(f"{url}/?workspace={run['id']}")
    toolbar=page.get_by_role("group",name="Map controls")
    toolbar.get_by_role("button",name="Next").wait_for()
    assert toolbar.get_by_role("button",name="Add question").count()==0
    questions=page.locator("#bank-card")
    questions.get_by_role("button",name="Add question",exact=True).click()
    editor=page.locator("#editor")
    assert editor.is_visible()
    page.keyboard.press("Escape")
    assert editor.is_hidden()
    button=questions.get_by_role("button",name="Add questions for classes")
    button.click()
    dialog=page.get_by_role("dialog",name="Add questions for classes")
    count=dialog.get_by_role("spinbutton",name="Questions per class")
    assert count.input_value()=="3"
    count.fill("2")
    page.route("**/class-questions",lambda route:route.fulfill(json=run,status=202))
    with page.expect_request(lambda r:r.url.endswith("/class-questions")) as request:
        dialog.get_by_role("button",name="Generate questions").click()
    assert request.value.post_data_json["questions_per_class"]==2
    assert dialog.is_hidden()


def test_document_length_histogram_has_quantitative_axes(studio_browser):
    page,_,url=studio_browser
    page.goto(url)
    page.evaluate("renderLengthHistogram([1, 3, 5, 16, 16, 16])")
    chart=page.locator("#length-chart")
    assert "Documents" in chart.text_content()
    assert "Words per document" in chart.text_content()
    assert page.locator("#histogram-peak").text_content()=="3"
    assert page.locator("#histogram-max").text_content()=="32"
    assert page.locator("#histogram > span").nth(8).get_attribute("title")=="16–17 words: 3 documents"
    page.evaluate("renderLengthHistogram([])")
    assert chart.get_attribute("hidden") is not None


def test_cluster_increment_is_only_available_for_fixed_count_methods(studio_browser):
    page,studio,url=studio_browser
    run=studio.new("Test corpus",[{"text":"A short document."}],[])
    page.goto(f"{url}/?workspace={run['id']}")
    page.wait_for_function("document.getElementById('top-summary').textContent === '1 documents'")
    field=page.locator("#cluster-n_clusters_increment")
    assert field.input_value()=="0"
    page.evaluate("document.getElementById('clustering-panel').open = true")
    method=page.locator("#cluster-algorithm")
    method.select_option("hdbscan",force=True)
    assert field.is_disabled()
    assert field.evaluate("el => el.parentElement.hidden")
    method.select_option("mst",force=True)
    assert not field.is_disabled()


def test_new_setup_starts_with_previous_server_config(studio_browser):
    page,_,url=studio_browser
    def old_config(route):
        response=route.fetch()
        config=response.json()
        config["defaults"]["cluster"].pop("n_clusters_increment",None)
        route.fulfill(response=response,json=config)
    page.route("**/api/config",old_config)
    page.goto(url)
    page.wait_for_function("document.getElementById('model-note').children.length > 0")
    assert page.locator("#browse-dataset").is_enabled()
    assert page.locator("#cluster-increment-help").is_hidden()
    assert page.locator("#notice").is_hidden()


@pytest.mark.parametrize("width",[390,1440])
def test_map_toolbar_stays_visible_past_the_map(studio_browser,width):
    page,studio,url=studio_browser
    run=studio.new("Test corpus",[{"text":"A short document."}],[])
    page.set_viewport_size({"width":width,"height":760})
    page.goto(f"{url}/?workspace={run['id']}")
    page.wait_for_function("document.getElementById('top-summary').textContent === '1 documents'")
    toolbar=page.get_by_role("group",name="Map controls")
    before=toolbar.bounding_box()
    map_box=page.locator("#map-card").bounding_box()
    assert before["x"]==pytest.approx(map_box["x"],abs=1)
    assert before["width"]==pytest.approx(map_box["width"],abs=1)
    right=page.locator(".controls")
    page.evaluate("""() => {
        document.getElementById('bank-card').open=true;
        document.getElementById('questions').style.minHeight='1200px';
        window.scrollTo(0,document.documentElement.scrollHeight);
    }""")
    page.wait_for_function("document.getElementById('map-card').getBoundingClientRect().bottom < 0")
    after=toolbar.bounding_box()
    assert after["y"]==pytest.approx(before["y"],abs=1)
    assert after["y"]+after["height"]<760
    if width==1440:
        sidebar_after=right.bounding_box()
        assert sidebar_after["y"]==pytest.approx(page.locator("#document").bounding_box()["y"],abs=1)
        assert sidebar_after["y"]+sidebar_after["height"]<=760
    page.locator("#open-setup").click()
    assert toolbar.is_hidden()


def test_display_method_changes_only_map_settings(studio_browser):
    page,studio,url=studio_browser
    run=studio.new("Map corpus",[{"text":"A short document."}],[])
    page.goto(f"{url}/?workspace={run['id']}")
    settings=page.locator("#display-settings")
    settings.locator("summary").click()
    method=settings.get_by_label("2D map method")
    assert method.input_value()=="imste"
    assert page.get_by_label("Discovery mode").count()==0
    assert "mode" not in page.evaluate("payload().filters")
    assert settings.get_by_label("Spanning trees").is_visible()
    assert settings.get_by_label("Neighbors",exact=True).is_hidden()
    scope=settings.get_by_label("Tuning scope")
    assert scope.input_value()=="all"
    scope.select_option("internal")
    assert page.evaluate("payload().display.tuning_scope")=="internal"

    method.select_option("umap")
    assert settings.get_by_label("Spanning trees").is_hidden()
    assert scope.is_hidden()
    settings.get_by_label("Neighbors",exact=True).fill("23")
    settings.get_by_label("Minimum distance").fill("0.25")
    settings.get_by_label("Metric").select_option("cosine")
    settings_data=page.evaluate("payload()")
    assert {k:v for k,v in settings_data["display"].items() if k.startswith("umap") or k=="method"}=={
        "method":"umap","umap_neighbors":23,"umap_min_dist":.25,"umap_metric":"cosine"}
    assert "method" not in settings_data["analysis"]

    method.select_option("imste")
    assert settings.get_by_label("Spanning trees").is_visible()
    assert settings.get_by_label("Neighbors",exact=True).is_hidden()
    method.select_option("umap")
    assert settings.get_by_label("Neighbors",exact=True).input_value()=="23"


def test_in_progress_questions_clusters_and_redraw(studio_browser):
    page,studio,url=studio_browser
    run=studio.new("Live corpus",[{"text":"A short document."}],[])
    page.route("**/cluster-preview",lambda route:route.fulfill(json={
        "file":"live-profiles.json","number":1,"document_round":0,"stage":"map",
        "cluster_profiles":[{"cluster":0,"size":1,"representatives":[],"questions":[]}]
    }))
    submitted=[]
    def redraw(route):
        submitted.append(route.request.post_data_json)
        route.fulfill(json={"number":0,"source_file":"saved.npz","coordinates":[[3,7]]})
    page.route("**/redraw-preview",redraw)
    page.route("**/view?*",lambda route:route.fulfill(json={
        "points":[{"row":0,"id":"story.txt","x":0,"y":0,"cluster":0}],
        "number":0,"clustered":True,"metrics":{},"bank":[],"cluster_profiles":[]
    }))
    page.goto(f"{url}/?workspace={run['id']}")
    page.wait_for_function("document.getElementById('top-summary').textContent === '1 documents'")
    page.evaluate("""() => {
        state.frames=[{number:0,file:'saved.npz',selected:[0],bank:[]}];
        state.job={status:'running',action:'advance',phase:'Screening candidates'};
        state.question_preview={round:1,questions:[{id:'draft',text:'Is it a fable?',decision_rule:'Look for a moral.'}]};
        state.cluster_preview={file:'live-profiles.json',number:1,stage:'map'};
        window.draw=(id,frame)=>{document.getElementById(id).dataset.lastX=frame.points[0].x};
        renderState();
    }""")
    page.get_by_text("Is it a fable?",exact=True).click()
    assert page.get_by_text("Look for a moral.").is_visible()
    page.evaluate("""() => {
        state.job.phase='Scoring documents';
        state.question_preview=null;
        state.review={round:1,questions:[{id:'draft',text:'Is it a fable?',decision_rule:'Look for a moral.',status:'ready'}]};
        renderState();
    }""")
    assert page.get_by_text("Look for a moral.").is_visible()
    assert page.get_by_role("switch",name="Use this question").is_disabled()
    assert page.get_by_role("button",name="Edit question").is_disabled()
    page.locator("#cluster-titles summary").first.click()
    assert page.get_by_text("Cluster 1",exact=True).is_visible()
    assert page.locator("#cluster-note").is_visible()
    page.locator("#display-settings summary").click()
    page.get_by_label("2D map method").select_option("umap")
    page.get_by_label("Neighbors",exact=True).fill("21")
    page.get_by_role("button",name="Redraw map").click()
    page.wait_for_function("document.getElementById('plot').dataset.lastX === '3'")
    page.wait_for_function("document.getElementById('redraw-note').textContent.includes('Discovery is unchanged')")
    assert submitted[0]["round"]==0 and submitted[0]["display"]["umap_neighbors"]==21
    assert page.evaluate("state.job.phase")=="Scoring documents"


@pytest.mark.parametrize("width",[390,1440])
def test_header_shows_running_version(studio_browser,width):
    from semantic_feature_discovery import __version__

    page,_,url=studio_browser
    page.set_viewport_size({"width":width,"height":900})
    page.goto(url)
    badge=page.locator("#app-header #studio-version")
    badge.wait_for()
    assert badge.text_content()==f"v{__version__}"
    assert page.request.get(f"{url}/api/config").json()["version"]==__version__
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")


@pytest.mark.parametrize("width",[390,1440])
def test_map_appearance_collapses_without_hiding_main_controls(studio_browser,width):
    page,studio,url=studio_browser
    run=studio.new("Map corpus",[{"text":"A short document."}],[])
    page.set_viewport_size({"width":width,"height":760})
    page.goto(f"{url}/?workspace={run['id']}")
    toolbar=page.get_by_role("group",name="Map controls")
    toolbar.wait_for()
    appearance=toolbar.locator("#map-appearance")
    disclosure=appearance.locator("summary")
    controls=[toolbar.locator(f"#{field}") for field in ("marker-outline","dot-size","color-palette","dot-contrast","dot-transparency")]
    main=[toolbar.locator(f"#{field}") for field in ("frame","compare","colors","advance","round-count")]
    assert all(control.is_visible() for control in main)
    assert all(control.is_hidden() for control in controls)
    assert disclosure.bounding_box()["y"] >= max(
        control.bounding_box()["y"]+control.bounding_box()["height"] for control in main)
    disclosure.focus()
    page.keyboard.press("Enter")
    assert all(control.is_visible() for control in controls+main)
    controls[0].select_option("white")
    controls[2].select_option("plasma")
    disclosure.click()
    assert all(control.is_hidden() for control in controls)
    assert all(control.is_visible() for control in main)
    disclosure.click()
    assert controls[0].input_value()=="white"
    assert controls[2].input_value()=="plasma"


def test_shift_click_labels_preserves_both_map_cameras(studio_browser):
    page,studio,url=studio_browser
    run=studio.new("Legend fixture",[{"text":"One document."}],[])
    page.goto(f"{url}/?workspace={run['id']}")
    page.wait_for_function("!$('studio').hidden && $('top-summary').textContent==='1 documents'")
    page.evaluate("""async () => {
        $('colors').value='label';
        $('comparison-pane').hidden=$('comparison').hidden=false;
        const points=['A','B','B','C','B'].map((label,row)=>({
            label,row,words:100+50*row,title:label,x:row*20,y:row%2
        }));
        await draw('plot',{number:1,points},false,()=>true);
        await draw('comparison',{number:0,points},true,()=>true);
        await Plotly.relayout($('plot'),{'xaxis.range':[5,35],'yaxis.range':[-10,20]});
        await Plotly.relayout($('comparison'),{'xaxis.range':[15,65],'yaxis.range':[-20,30]});
    }""")
    snapshot="""() => ['plot','comparison'].map(id=>{
        const p=$(id), axes=p._fullLayout;
        return [axes.xaxis.range.slice(),axes.yaxis.range.slice(),axes.width,axes.height,
            p.data.map(t=>[t.meta,t.x.slice(),t.y.slice(),t.marker.size.slice()])];
    })"""
    before=page.evaluate(snapshot)
    legend=page.locator("#plot-selectors")
    a,b,c=[legend.get_by_role("button",name=name,exact=True) for name in "ABC"]

    def verify(groups):
        page.wait_for_function("""groups => $('plot').data.filter(t=>t.visible).map(t=>t.meta).sort().join()===groups""",arg=groups)
        assert page.evaluate(snapshot)==before
        assert page.evaluate("$('comparison').data.every(t=>t.visible)")

    c.click()
    verify("A,B")
    a.click(modifiers=["Shift"])
    verify("A")
    b.click(modifiers=["Shift"])
    verify("A,B")
    a.click(modifiers=["Shift"])
    verify("B")
    b.click(modifiers=["Shift"])
    verify("")
    page.locator("#plot-show-all-labels").click()
    verify("A,B,C")
    a.dblclick()
    verify("A,B,C")


def test_document_size_contrast_updates_both_maps_without_resetting_zoom(studio_browser):
    page, studio, url = studio_browser
    run = studio.new("Map corpus", [{"text": "One document."}], [])
    page.goto(f"{url}/?workspace={run['id']}")
    page.locator("#map-appearance summary").click()
    page.evaluate("""() => {
        document.querySelector('#colors').value='label';
        $('comparison-pane').hidden=$('comparison').hidden=false;
        const points=[15,200,4000,null].map((words,row)=>({
            words, row, title:'Document '+row, label:row===3?'B':'A', x:row, y:row%2
        }));
        draw('plot',{number:1,points},false,()=>true);
        draw('comparison',{number:0,points},false,()=>true);
    }""")
    page.wait_for_function("['plot','comparison'].every(id=>$(id).data?.length===2)")
    page.evaluate("""() => Plotly.relayout($('plot'),{
        'xaxis.range':[-2,6],'yaxis.range':[-3,5]
    })""")
    zoom = page.evaluate("() => $('plot').layout.xaxis.range")
    sizes = """() => ['plot','comparison'].map(id=>$(id).data.flatMap(t=>t.marker.size))"""
    before = page.evaluate(sizes)
    assert before[0] == before[1]
    assert before[0][0] < 8 < before[0][2]
    assert before[0][1] == before[0][3] == 8

    slider = page.get_by_role("slider",name="Size contrast")
    slider.press("End")
    page.wait_for_function("['plot','comparison'].every(id=>$(id).data[0].marker.size[2]>20)")
    after = page.evaluate(sizes)
    assert after[0] == after[1]
    assert after[0][0] < before[0][0]
    assert after[0][1] == after[0][3] == 8
    slider.press("Home")
    page.wait_for_function("['plot','comparison'].every(id=>$(id).data[0].marker.size.every(n=>n===8))")
    assert slider.get_attribute("aria-valuetext") == "Equal sizes"
    page.get_by_role("slider",name="Dot size",exact=True).press("End")
    page.wait_for_function("['plot','comparison'].every(id=>$(id).data[0].marker.size.every(n=>n===24))")
    assert page.evaluate("() => $('plot').layout.xaxis.range") == zoom
    page.reload()
    page.locator("#map-appearance summary").click()
    assert slider.input_value() == "0"
    assert page.get_by_role("slider",name="Dot size",exact=True).input_value() == "300"


def test_point_transparency_updates_both_maps_without_resetting_zoom(studio_browser):
    page, studio, url = studio_browser
    run = studio.new("Map corpus", [{"text": "One document."}], [])
    page.goto(f"{url}/?workspace={run['id']}")
    page.locator("#map-appearance summary").click()
    draw_maps = """() => {
        $('colors').value='label';
        $('comparison-pane').hidden=$('comparison').hidden=false;
        const points=[0,1,2].map(row=>({
            words:100, row, title:'Document '+row, label:row===2?'B':'A', x:row, y:row%2
        }));
        draw('plot',{number:1,points},false,()=>true);
        draw('comparison',{number:0,points},false,()=>true);
    }"""
    opacity_is = """opacity => ['plot','comparison'].every(id=>
        $(id).data?.length===2 && $(id).data.every(t=>Math.abs(t.marker.opacity-opacity)<1e-8)
    )"""
    page.evaluate(draw_maps)
    page.wait_for_function(opacity_is,arg=.84)
    page.evaluate("""() => Promise.all(['plot','comparison'].map(id=>Plotly.relayout($(id),{
        'xaxis.range':[-2,6],'yaxis.range':[-3,5]
    })))""")
    ranges = """() => ['plot','comparison'].map(id=>['xaxis','yaxis'].map(axis=>$(id).layout[axis].range))"""
    before = page.evaluate(ranges)
    slider = page.get_by_role("slider",name="Point transparency")
    slider.fill("94")
    page.wait_for_function(opacity_is,arg=.06)
    assert page.locator("#dot-transparency-number").input_value()=="94"
    assert slider.get_attribute("aria-valuetext")=="94% transparent"
    assert page.evaluate(ranges)==before
    page.reload()
    page.locator("#map-appearance summary").click()
    assert slider.input_value()=="94"
    page.evaluate(draw_maps)
    page.wait_for_function(opacity_is,arg=.06)


@pytest.mark.parametrize("width",[390,1440])
def test_map_sliders_have_synced_numeric_steppers(studio_browser,width):
    page,studio,url=studio_browser
    run=studio.new("Numeric controls",[{"text":"One document."}],[])
    page.set_viewport_size({"width":width,"height":880})
    page.goto(f"{url}/?workspace={run['id']}")
    page.locator("#map-appearance summary").click()

    for id,name,entry,step_in,step_up,slide in (
        ("dot-size","dot size","125","125","130","145"),
        ("dot-contrast","size contrast","2.8","2.8","2.9","3"),
        ("dot-transparency","point transparency","94","94","95","96"),
    ):
        slider=page.locator("#"+id)
        number=page.locator("#"+id+"-number")
        assert number.is_visible()
        number.fill(entry)
        number.press("Enter")
        assert slider.input_value()==step_in
        page.get_by_role("button",name="Increase "+name,exact=True).click()
        assert slider.input_value()==step_up
        page.get_by_role("button",name="Decrease "+name,exact=True).click()
        assert slider.input_value()==step_in
        number.press("ArrowUp")
        assert slider.input_value()==step_up
        slider.fill(slide)
        assert float(number.input_value())==float(slide)

    transparency=page.locator("#dot-transparency-number")
    transparency.fill("120")
    transparency.press("Enter")
    assert transparency.input_value()=="100"
    transparency.fill("")
    transparency.blur()
    assert transparency.input_value()=="100"
    page.reload()
    page.locator("#map-appearance summary").click()
    assert page.locator("#dot-size-number").input_value()=="145"
    assert page.locator("#dot-contrast-number").input_value()=="3.0"
    assert transparency.input_value()=="100"


def test_progress_roadmap_distinguishes_finished_reused_and_awaiting_review(studio_browser):
    page, studio, url = studio_browser
    run = studio.new("Progress fixture", [{"text": "A document."}], [])
    page.goto(f"{url}/?workspace={run['id']}")
    page.locator("#studio").wait_for()
    finished = dict(status="complete", action="advance", discovery_round=2, elapsed=105,
                    phase="Round 2 complete · map unchanged", phase_count=7, phase_index=6, phases_done=7,
                    phase_plan=["prepare","questions","score","cluster","map","save","titles"],
                    phase_durations={"prepare":1.5,"questions":98,"save":0.5})
    page.evaluate("job => renderJob(job)", finished)
    page.get_by_role("button", name="Explain progress").click()
    dialog = page.get_by_role("dialog", name="Progress explained")
    assert dialog.locator(".job-overview-badge").inner_text() == "Finished"
    assert dialog.locator(".job-step.is-current").count() == 0
    assert dialog.locator(".job-step.is-completed").count() == 3
    assert dialog.locator(".job-step.is-not-needed").count() == 4
    assert dialog.locator(".job-step-duration").all_text_contents() == ["Took 1s", "Took 1m 38s", "Took <1s"]
    assert dialog.locator(".job-step.is-not-needed .job-step-duration").count() == 0
    assert dialog.locator(".job-estimate").count() == 0

    paused = dict(status="complete", action="advance", discovery_round=3, elapsed=65, phase="Review 10 questions",
                  phase_count=2, phase_index=2, phases_done=2, phase_plan=["prepare","questions"],
                  phase_durations={"prepare":2,"questions":62}, manual_review_eta=True)
    page.evaluate("job => { state.review = {questions: []}; renderJob(job); }", paused)
    assert dialog.locator(".job-overview-badge").inner_text() == "Paused for question review"
    assert dialog.locator(".job-step.is-upcoming").count() == 5
    assert dialog.locator(".job-step.is-current").count() == 0
    assert "Choose Finish round" in dialog.locator(".job-operation").inner_text()


def test_completed_progress_step_without_measurement_says_time_not_recorded(studio_browser):
    page, studio, url = studio_browser
    run = studio.new("Progress fixture", [{"text": "A document."}], [])
    page.goto(f"{url}/?workspace={run['id']}")
    page.locator("#studio").wait_for()
    job = dict(status="running", action="round", phase="Discovering questions",
               phase_count=3, phase_index=2, phases_done=1, phase_key="questions",
               phase_plan=["prepare","questions","score"])
    page.evaluate("job => renderJob(job)", job)
    page.get_by_role("button", name="Explain progress").click()
    dialog = page.get_by_role("dialog", name="Progress explained")
    completed = dialog.locator(".job-step.is-completed")
    assert completed.locator(".job-step-duration").inner_text() == "Time not recorded"
    page.evaluate("job => renderJob(job)", {**job, "phase_durations":{"prepare":17}})
    assert completed.locator(".job-step-duration").inner_text() == "Took 17s"
    assert dialog.locator(".job-step-duration").count() == 1


def test_shortlist_settings_and_unchecked_reader(studio_browser):
    page,_,url=studio_browser
    page.goto(url)
    page.wait_for_function("document.getElementById('discovery-scoring_mode')?.value === 'hybrid'")
    result=page.evaluate("""() => {
      const mode=$('discovery-scoring_mode'), top=$('discovery-scoring_top_k'),
        weight=$('discovery-scoring_semantic_weight');
      const hidden=()=>[top.parentElement.hidden,weight.parentElement.hidden];
      const defaultMode=mode.value, defaultTop=top.valueAsNumber;
      mode.value='exhaustive'; mode.dispatchEvent(new Event('change'));
      const exhaustive=hidden();
      copyForm('discovery',{...config.defaults.discovery,scoring_mode:'lexical',scoring_top_k:12000});
      const lexical=hidden(), lexicalValue=readForm('discovery').scoring_top_k;
      mode.value='hybrid'; mode.dispatchEvent(new Event('change'));
      const hybrid=hidden();
      const baseline=$('analysis-reference_kind');
      baseline.value='lexical_only'; baseline.dispatchEvent(new Event('change'));
      const lexicalFallback=mode.value;
      readerScores=[{text:'Does it discuss trains?',checked:false,applicability:0,product:0}];
      renderDocumentScores();
      return {defaultMode,defaultTop,lexicalFallback,exhaustive,lexical,hybrid,lexicalValue,baseline:$('analysis-reference_kind').options.length,
        note:$('doc-features').textContent,meters:$('doc-features').querySelectorAll('[role=meter]').length};
    }""")
    assert result=={"defaultMode":"hybrid","defaultTop":500,"lexicalFallback":"lexical","exhaustive":[True,True],"lexical":[False,True],"hybrid":[False,False],
                   "lexicalValue":12000,"baseline":2,"note":"Does it discuss trains?Not checked · outside shortlist",
                   "meters":0}


def test_new_runs_default_to_local_hierarchical_density(studio_browser):
    page,_,url=studio_browser
    page.goto(url)
    page.wait_for_function("document.getElementById('cluster-algorithm')?.value === 'density_tree_hierarchical_local'")
    result=page.evaluate("""() => {
      const method=$('cluster-algorithm');
      const initial={name:method.selectedOptions[0].textContent,help:$('local-hierarchical-density-help').hidden,
                     count:$('cluster-n_clusters').disabled};
      copyForm('cluster',{...config.defaults.cluster,algorithm:'density_tree_hierarchical'});
      return {initial,after:method.value,legacyHelp:$('hierarchical-density-help').hidden,
              localHelp:$('local-hierarchical-density-help').hidden};
    }""")
    assert result=={"initial":{"name":"Density tree (hierarchical, local density)","help":False,"count":False},
                   "after":"density_tree_hierarchical","legacyHelp":False,"localHelp":True}
