import threading

from Integration.socket_inference_coordinator import InferenceCoordinator


def test_active_session_does_not_starve_another_session():
    processed = []
    first_worker_started = threading.Event()
    release_first_worker = threading.Event()
    second_worker_processed = threading.Event()

    def callback(session_id, _item):
        processed.append(session_id)
        if session_id == "session-a":
            first_worker_started.set()
            release_first_worker.wait(2)
        if session_id == "session-b":
            second_worker_processed.set()

    coordinator = InferenceCoordinator(callback)
    coordinator.register("session-a")
    coordinator.register("session-b")
    assert coordinator.enqueue("session-a", b"a", first_frame=0)
    assert first_worker_started.wait(2)
    assert coordinator.enqueue("session-b", b"b", first_frame=0)
    assert second_worker_processed.wait(2)

    release_first_worker.set()
    coordinator.wait_for_idle("session-a")
    coordinator.wait_for_idle("session-b")
    coordinator.close_session("session-a")
    coordinator.close_session("session-b")
    coordinator.close(wait=True)

    assert processed == ["session-a", "session-b"]


def test_closed_session_rejects_new_audio_but_drains_previous_audio():
    processed = []
    coordinator = InferenceCoordinator(lambda session_id, item: processed.append((session_id, item)))
    coordinator.register("session-a")
    assert coordinator.enqueue("session-a", b"before-stop")
    coordinator.close_session("session-a")
    assert not coordinator.enqueue("session-a", b"after-stop")
    coordinator.wait_for_idle("session-a")
    coordinator.close(wait=True)

    assert processed == [("session-a", b"before-stop")]
