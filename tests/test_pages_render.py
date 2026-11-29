# -*- coding: utf-8 -*-
"""Every page renders once, offline, without raising.

The eight scripts in ``src/pages`` were the one part of the app nothing ran:
a page is executed by Streamlit's own script runner, so a ``NameError`` in a
branch that only fires after a ``st.button`` -- or a ``TypeError`` in a chart
built from an empty frame -- shipped without a single test turning red.

``streamlit.testing.v1.AppTest`` runs a page the way the server does, which is
the only way to reach that code. Two things come out of one run:

* ``at.exception`` must be empty -- an uncaught error anywhere in the page;
* the page must have produced text -- else a page that renders nothing but a
  bare layout would pass, which is the failure mode the app's own
  ``except Exception`` clauses make most likely.

The run is hermetic. This machine holds a 160 MB response archive under
``f1_cache/``, and a page that reads it is not a rendered page being tested,
it is a page reading yesterday's network: the same test would then say
something different on a fresh checkout. So the data layer is stubbed *below*
the pages -- at ``openf1_client.fetch_json``, ``jolpica._fetch``,
``fastf1.get_session`` and ``requests.get`` -- and every cache root is moved
into ``tmp_path``. The pages therefore walk their degradation path: no
session, no results, and whatever they draw when the feed is down.

:copyright: (c) 2025 F1 Analytics
:license: MIT
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PAGES_DIR = ROOT / "src" / "pages"

# The eight page scripts, in navigation order. Names, not paths: the id of each
# parametrised case is then the page the user opens, not a temp path.
PAGE_NAMES = (
    "1_Home.py",
    "2_HeadToHead.py",
    "3_Predictor.py",
    "4_Report.py",
    "5_Replay.py",
    "6_Analysis.py",
    "7_Competitor.py",
    "8_TyreStrategy.py",
)

# No page is skipped. ``5_Replay`` is the one that looked like it would be: its
# player is built from a telemetry payload that only exists once a session
# loads. With the feed down the page draws its "pick a session, then load it"
# state instead -- a branch a user really sees during an outage -- so it is
# executed like every other page and covered by the same two assertions. A page
# that needed a skip would need ``pytest.mark.skip`` here, with the reason.


def _unreachable(*_args, **_kwargs):
    """Stand-in for a feed call: the service cannot be reached.

    ``RuntimeError`` is what the data modules treat as "the feed is down"
    (``openf1_results.build_season_results`` and ``shared.load_race_data`` both
    catch it and return ``None``), so the pages take the branch a user sees
    during an outage rather than a branch invented for this test.
    """
    raise RuntimeError("offline: the data layer is stubbed by the render test")


def _describe(element):
    """One exception element as text a failing assert can actually show.

    Streamlit redacts the message itself ("the original error message is
    redacted to prevent data leaks") and writes the traceback to the log, so
    the frames are the only in-process evidence of *where* a page broke. They
    name the file, the line and the statement, which is what a reader needs to
    find the bug.
    """
    message = str(getattr(element, "value", element))
    frames = [str(frame) for frame in (getattr(element, "stack_trace", None) or []) if frame]
    return f"{message} -- frames: {' / '.join(frames)}" if frames else message


@pytest.fixture
def offline_rendering(monkeypatch, tmp_path):
    """Make the data layer unreachable and every cache unwritable.

    Patched on modules already in ``sys.modules``, which is where the page's
    own ``import openf1_client`` will look: the page scripts use the app's flat
    import style, so only the bare module names matter here.
    """
    # pytest's conftest puts both roots on the path, but the fixture imports the
    # app modules itself, before any page body has had a chance to.
    for entry in (str(ROOT), str(ROOT / "src")):
        if entry not in sys.path:
            sys.path.insert(0, entry)

    import config
    import fastf1
    import jolpica
    import openf1_client
    import requests

    # Cache roots, moved off the repository. ``openf1_client`` reads
    # F1LAB_CACHE_DIR at import time, which has already happened by now, so the
    # module constants are redirected directly -- the env var only covers a
    # module imported later in the run.
    monkeypatch.setenv("F1LAB_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(openf1_client, "CACHE_ROOT", tmp_path / "openf1")
    monkeypatch.setattr(openf1_client, "_MISSING_ROOT",
                        tmp_path / "openf1" / "missing")
    monkeypatch.setattr(jolpica, "CACHE_ROOT", tmp_path / "jolpica")
    monkeypatch.setattr(config.FASTF1_CONFIG, "cache_dir", tmp_path / "f1_cache")

    # The three feeds the pages reach data through.
    monkeypatch.setattr(openf1_client, "fetch_json", _unreachable)
    monkeypatch.setattr(jolpica, "_fetch", lambda _path: None)
    monkeypatch.setattr(fastf1, "get_session", _unreachable)

    # ``requests.get`` is the floor under everything else: the FastF1 archive
    # probe in ``shared._fastf1_archive_reachable`` and the weather fetch in
    # ``wx`` do not go through the feed modules, and one stray call there would
    # put the suite back on the network.
    def _no_http(*_args, **_kwargs):
        raise requests.ConnectionError("offline: the render test blocks HTTP")

    monkeypatch.setattr(requests, "get", _no_http)


def test_every_page_on_disk_is_covered():
    """A ninth page must not slip past this file unnoticed.

    ``PAGE_NAMES`` is written out rather than globbed so the parametrised case
    ids name the page a reader knows, which only stays honest if the list and
    the folder are checked against each other.
    """
    on_disk = sorted(path.name for path in PAGES_DIR.glob("*.py"))
    assert on_disk == sorted(PAGE_NAMES), (
        "src/pages and PAGE_NAMES disagree, so a page is never rendered by this "
        f"test: {set(on_disk) ^ set(PAGE_NAMES)}"
    )


@pytest.mark.parametrize("page", PAGE_NAMES)
def test_page_renders_without_an_exception(page, offline_rendering):
    """The page runs to the end and leaves something on the screen.

    ``offline_rendering`` is requested for its side effects; it is what puts
    the stubs in place for the ``at.run()`` below.
    """
    from streamlit.testing.v1 import AppTest

    script = PAGES_DIR / page
    assert script.is_file(), f"{page} is not in src/pages"

    # The page is executed by Streamlit's runner here, not imported: a page
    # behaves differently when its body is exec'd with a script-run context
    # (st.cache_*, st.session_state, the element tree), and that context is the
    # one that ships.
    app = AppTest.from_file(str(script), default_timeout=120)
    app.run()

    failures = [_describe(item) for item in app.exception]
    warnings = [str(getattr(item, "value", item)) for item in app.error]
    assert not failures, (
        f"{page} raised {len(failures)} exception(s): "
        + " | ".join(failures)
        + (f" -- and put this on the screen: {' | '.join(warnings)}"
           if warnings else "")
    )

    # Markdown carries almost everything these pages draw (hero bands, cards,
    # captions); st.title/st.header are checked too so a future page that opens
    # with a heading still counts. An empty string does not: a page that calls
    # st.markdown('') a hundred times has rendered nothing.
    blocks = [block.value for block in app.markdown]
    blocks += [block.value for block in app.title]
    blocks += [block.value for block in app.header]
    text = " ".join(str(block) for block in blocks).strip()
    assert text, (
        f"{page} rendered no text: {len(app.markdown)} markdown, "
        f"{len(app.title)} title, {len(app.header)} header element(s)"
    )
