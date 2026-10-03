"""``ThreadPoolRunner`` wired into ``StudioController`` end-to-end
(prompt5.md タスク1: 実行基盤を同期から非同期へ格上げ).

Every other controller/window test in this tree uses ``debounce_ms=0`` and
the implicit ``SynchronousRunner`` default, which is deliberate — it keeps
those tests deterministic and fast. This file is the one place that swaps in
the real async runner ``src/seisbricks/__main__.py`` now ships with, and
proves the existing stale-while-revalidate / in-place-update contracts
(prompt3.md タスク6) still hold when recompute genuinely happens on a
background thread instead of inline.
"""

from __future__ import annotations

from src.seisbricks.app.document import Document
from src.seisbricks.core.engine.cache import CacheStore
from src.seisbricks.core.engine.scheduler import ThreadPoolRunner
from src.seisbricks.ui.controller import StudioController

SMALL = {"n_channels": 4, "n_samples": 64, "noise": 0.0}


def test_recompute_completes_asynchronously_and_updates_the_window(qtbot, registry, cache):
    controller = StudioController(
        document=Document(),
        registry=registry,
        cache=CacheStore(),
        debounce_ms=0,
        runner=ThreadPoolRunner(),
    )
    try:
        lane = controller.add_synthetic_lane(name="shot1", **SMALL)
        window = controller.open_waveform(lane.id)
        assert window is not None

        # The background thread hadn't necessarily finished by the time
        # open_waveform() returned — that is the whole point of async
        # execution (recompute_now()/open_waveform()'s documented "run can
        # still be None" seam). Either way, it must resolve shortly.
        qtbot.waitUntil(lambda: window.frame is not None, timeout=2000)
        assert window.frame.n_traces == SMALL["n_channels"]

        # synthetic.gain (not a core_bridge op): those expect a
        # SingleProcesser-shaped ``data`` the synthetic lane doesn't have.
        controller.insert_block("synthetic.gain", {"factor": 2.0}, [lane.id])

        qtbot.waitUntil(lambda: controller.last_run is not None and not window.is_stale, timeout=2000)
        assert window.frame is not None
        # in-place update: still exactly one window for this lane
        assert controller.open_window_count() == 1
    finally:
        for _key, handle in controller.window_registry.items():
            handle.close()
