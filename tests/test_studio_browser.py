"""Browser regression tests; optional Playwright and Chrome/Chromium."""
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
    browse,previous,location,tier=boxes("browse-dataset","workspace","run-location","tier")
    assert browse["height"]>=36
    assert all(box["height"]==pytest.approx(browse["height"]) for box in (previous,location,tier))
    assert browse["y"]==pytest.approx(previous["y"])
    assert location["y"]==pytest.approx(tier["y"])
    assert location["y"]>browse["y"]+browse["height"]
    assert location["x"]==pytest.approx(browse["x"])
    assert tier["x"]==pytest.approx(previous["x"])
    assert location["width"]==pytest.approx(browse["width"])
    assert tier["width"]==pytest.approx(previous["width"])
    page.locator("#tier").select_option("accurate")
    assert "embeddinggemma-2:740m" in page.locator("#model-note").inner_text()
    page.locator("#run-location").select_option("online")
    page.locator("#api-credentials summary").click()
    provider,key_source=boxes("online-provider","key-source")
    assert provider["height"]==pytest.approx(browse["height"])
    assert key_source["height"]==pytest.approx(browse["height"])
    assert provider["y"]>boxes("tier")[0]["y"]+tier["height"]
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
