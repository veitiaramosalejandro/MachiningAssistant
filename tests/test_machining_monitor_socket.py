import asyncio
import json
from uuid import uuid4

import pytest

from Integration.machining_monitor_socket import (
    MachiningMonitorSocketServer,
    encode_message,
    read_message,
)


def test_encode_message_uses_big_endian_length_and_protocol_envelope():
    request_id = uuid4()
    frame = encode_message("analysis.ping", request_id, {})
    size = int.from_bytes(frame[:4], "big")
    body = json.loads(frame[4:].decode("utf-8"))

    assert size == len(frame) - 4
    assert body == {
        "type": "analysis.ping",
        "requestId": str(request_id),
        "payload": {},
        "version": 1,
    }


def test_read_message_rejects_oversized_frame():
    async def scenario():
        reader = asyncio.StreamReader()
        reader.feed_data((1024 * 1024 + 1).to_bytes(4, "big"))
        reader.feed_eof()
        with pytest.raises(ValueError, match="invalid TCP frame length"):
            await read_message(reader)

    asyncio.run(scenario())


def test_read_message_redacts_credentials_from_protocol_diagnostics(capsys):
    async def scenario():
        reader = asyncio.StreamReader()
        reader.feed_data(encode_message("analysis.start", uuid4(), {"username": "user", "password": "secret"}))
        reader.feed_eof()
        await read_message(reader)

    asyncio.run(scenario())
    output = capsys.readouterr().out
    assert "secret" not in output
    assert output == ""


def test_dispatch_validates_start_and_returns_accepted_state():
    async def scenario():
        session_id = str(uuid4())
        server = MachiningMonitorSocketServer(
            certificate_file="unused-for-dispatch-test.pem",
            on_start=lambda payload: {"state": "audioReady", "machineId": payload.get("machineId")},
        )
        result = await server._dispatch(
            "analysis.start",
            {
                "sessionId": session_id,
                "url": "rtsp://127.0.0.1:8555/audio",
                "username": "audio",
                "password": "secret",
                "origin": "Driver",
                "leaseSeconds": 20,
                "aiMode": 2,
            },
        )
        assert result == {"state": "audioReady", "machineId": None, "sessionId": session_id}

    asyncio.run(scenario())


def test_dispatch_accepts_current_analyzer_commands_and_direct_context_data():
    async def scenario():
        session_id = str(uuid4())
        received = []
        initial = []
        machines = []
        server = MachiningMonitorSocketServer(
            certificate_file="unused-for-dispatch-test.pem",
            on_start=lambda payload: "accepted",
            on_initial_context=lambda payload: initial.append(payload) or "initialContextAccepted",
            on_data=lambda payload: received.append(payload) or "dataAccepted",
            on_machine_list=lambda payload: machines.append(payload) or "machineListAccepted",
        )
        assert (await server._dispatch("analysis.ping", {}))["capabilities"] == ["machineList"]
        await server._dispatch(
            "analysis.machineList",
            {"machines": [{"machineId": str(uuid4()), "machineName": "CNC A", "aiMode": 2}]},
        )
        await server._dispatch(
            "analysis.start",
            {
                "sessionId": session_id,
                "url": "rtsp://127.0.0.1:8555/audio",
                "username": "audio",
                "password": "secret",
                "origin": "Driver",
                "leaseSeconds": 20,
                "aiMode": 2,
            },
        )
        await server._dispatch(
            "analysis.initialContext",
            {
                "sessionId": session_id,
                "revisionId": str(uuid4()),
                "context": {"programName": "OPERATOR.NC"},
                "receivedAtUtc": "2026-12-03T10:00:00+00:00",
                "aiMode": 2,
            },
        )
        data = await server._dispatch(
            "analysis.data",
            {
                "sessionId": session_id,
                "sequence": 1,
                "kind": "context",
                "data": {"schemaVersion": 6, "contextId": str(uuid4()), "parameters": {}},
                "positionSeconds": 4.5,
                "aiMode": 2,
            },
        )
        assert data["state"] == "dataAccepted"
        assert received[0]["aiMode"] == 2
        assert received[0]["data"]["schemaVersion"] == 6
        assert len(initial) == 1
        assert machines[0]["machines"][0]["aiMode"] == 2
        await server._dispatch("analysis.stop", {"sessionId": session_id})

    asyncio.run(scenario())


def test_stop_is_idempotent_while_finalization_is_in_progress():
    async def scenario():
        session_id = str(uuid4())
        release = asyncio.Event()

        async def on_stop(_payload):
            await release.wait()
            return "stopped"

        server = MachiningMonitorSocketServer(
            certificate_file="unused-for-dispatch-test.pem",
            on_start=lambda _payload: "accepted",
            on_stop=on_stop,
        )
        await server._dispatch(
            "analysis.start",
            {
                "sessionId": session_id,
                "url": "rtsp://127.0.0.1:8555/audio",
                "username": "audio",
                "password": "secret",
                "origin": "Driver",
                "leaseSeconds": 60,
                "aiMode": 0,
            },
        )

        stopping = asyncio.create_task(server._dispatch("analysis.stop", {"sessionId": session_id}))
        await asyncio.sleep(0)
        assert await server._dispatch("analysis.stop", {"sessionId": session_id}) == {
            "sessionId": session_id,
            "state": "stopping",
        }
        release.set()
        assert await stopping == {"sessionId": session_id, "state": "stopped"}
        assert await server._dispatch("analysis.stop", {"sessionId": session_id}) == {
            "sessionId": session_id,
            "state": "alreadyStopped",
        }

    asyncio.run(scenario())


def test_dispatch_rejects_embedded_rtsp_credentials():
    async def scenario():
        server = MachiningMonitorSocketServer(certificate_file="unused-for-dispatch-test.pem")
        with pytest.raises(ValueError, match="without embedded credentials"):
            await server._dispatch(
                "analysis.start",
                {
                    "sessionId": str(uuid4()),
                    "url": "rtsp://user:password@127.0.0.1:8555/audio",
                    "username": "audio",
                    "password": "secret",
                },
            )

    asyncio.run(scenario())


def test_ai_mode_zero_registers_without_starting_rtsp_worker():
    async def scenario():
        session_id = str(uuid4())
        server = MachiningMonitorSocketServer(
            certificate_file="unused-for-dispatch-test.pem",
            ffmpeg="__missing_ffmpeg__",
            on_start=lambda _payload: "accepted",
        )
        response = await server._dispatch("analysis.start", {
            **_start_payload(session_id), "aiMode": 0, "waitForAudio": True,
        })
        assert response["state"] == "accepted"
        assert server._sessions[session_id].audio is None
        await server._dispatch("analysis.stop", {"sessionId": session_id})

    asyncio.run(scenario())


class _MemoryWriter:
    def __init__(self):
        self.data = bytearray()
        self.drain_calls = 0
        self.closed = False

    def write(self, data):
        self.data.extend(data)

    async def drain(self):
        self.drain_calls += 1

    def close(self):
        self.closed = True

    async def wait_closed(self):
        return None

    def get_extra_info(self, _name):
        return None


def _start_payload(session_id):
    return {
        "sessionId": session_id,
        "url": "rtsp://127.0.0.1:8555/audio",
        "username": "audio",
        "password": "secret",
        "origin": "Driver",
        "leaseSeconds": 20,
        "aiMode": 1,
    }


def _initial_context_payload(session_id, revision_id, *, context=None):
    return {
        "sessionId": session_id,
        "revisionId": revision_id,
        "context": context or {"programName": "OPERATOR.NC"},
        "receivedAtUtc": "2026-12-03T10:00:00.0000000Z",
        "aiMode": 1,
    }


def test_initial_context_wire_flow_is_correlated_idempotent_and_keeps_socket_open():
    async def scenario():
        session_id = str(uuid4())
        revision_id = str(uuid4())
        initial_calls = []
        sent_responses = []
        server = MachiningMonitorSocketServer(
            certificate_file="unused-for-dispatch-test.pem",
            ffmpeg="__missing_ffmpeg__",
            on_start=lambda _payload: "accepted",
            on_initial_context=lambda payload: initial_calls.append(payload) or "initialContextAccepted",
            on_data=lambda _payload: "dataAccepted",
            on_heartbeat=lambda _payload: "alive",
            on_stop=lambda _payload: "stopped",
            on_response=sent_responses.append,
        )
        reader = asyncio.StreamReader()
        writer = _MemoryWriter()
        request_ids = [str(uuid4()) for _ in range(6)]
        frames = [
            encode_message("analysis.start", request_ids[0], _start_payload(session_id)),
            encode_message("analysis.initialContext", request_ids[1], _initial_context_payload(session_id, revision_id)),
            encode_message("analysis.initialContext", request_ids[2], _initial_context_payload(session_id, revision_id)),
            encode_message(
                "analysis.data",
                request_ids[3],
                {
                    "sessionId": session_id,
                    "sequence": 1,
                    "kind": "context",
                    "data": {"schemaVersion": 6},
                    "positionSeconds": 0,
                    "aiMode": 1,
                },
            ),
            encode_message("analysis.heartbeat", request_ids[4], {"sessionId": session_id}),
            encode_message("analysis.stop", request_ids[5], {"sessionId": session_id}),
        ]
        task = asyncio.create_task(server._handle_client(reader, writer))
        combined = b"".join(frames)
        reader.feed_data(combined[:11])
        await asyncio.sleep(0)
        reader.feed_data(combined[11:])
        reader.feed_eof()
        await task

        response_reader = asyncio.StreamReader()
        response_reader.feed_data(bytes(writer.data))
        response_reader.feed_eof()
        responses = [await read_message(response_reader) for _ in frames]
        assert [item["type"] for item in responses] == ["analysis.accepted"] * 6
        assert [item["requestId"] for item in responses] == request_ids
        assert responses[1]["payload"]["state"] == "initialContextAccepted"
        assert responses[2]["payload"]["state"] == "initialContextAccepted"
        assert len(initial_calls) == 1
        assert len(sent_responses) == 6
        assert all(item["type"] == "analysis.accepted" for item in sent_responses)
        assert writer.drain_calls == 6
        assert writer.closed

        await server.stop()

    asyncio.run(scenario())


def test_initial_context_revision_conflict_and_new_revision_are_deterministic():
    async def scenario():
        session_id = str(uuid4())
        revision_one = str(uuid4())
        revision_two = str(uuid4())
        calls = []
        server = MachiningMonitorSocketServer(
            certificate_file="unused-for-dispatch-test.pem",
            on_start=lambda _payload: "accepted",
            on_initial_context=lambda payload: calls.append(payload) or "initialContextAccepted",
        )
        await server._dispatch("analysis.start", _start_payload(session_id))
        first = _initial_context_payload(session_id, revision_one)
        assert (await server._dispatch("analysis.initialContext", first))["state"] == "initialContextAccepted"
        assert (await server._dispatch("analysis.initialContext", dict(first)))["state"] == "initialContextAccepted"
        with pytest.raises(ValueError, match="conflicting initial context revision"):
            await server._dispatch(
                "analysis.initialContext",
                _initial_context_payload(session_id, revision_one, context={"programName": "OTHER.NC"}),
            )
        assert (await server._dispatch("analysis.initialContext", _initial_context_payload(session_id, revision_two)))["state"] == "initialContextAccepted"
        assert len(calls) == 2
        await server._dispatch("analysis.stop", {"sessionId": session_id})

    asyncio.run(scenario())


def test_handler_error_is_logged_without_secrets():
    async def scenario(logs):
        session_id = str(uuid4())
        revision_id = str(uuid4())
        server = MachiningMonitorSocketServer(
            certificate_file="unused-for-dispatch-test.pem",
            ffmpeg="__missing_ffmpeg__",
            on_start=lambda _payload: "accepted",
            on_initial_context=lambda _payload: (_ for _ in ()).throw(RuntimeError("password=secret")),
            logger=logs.append,
        )
        reader = asyncio.StreamReader()
        writer = _MemoryWriter()
        task = asyncio.create_task(server._handle_client(reader, writer))
        reader.feed_data(
            encode_message("analysis.start", str(uuid4()), _start_payload(session_id))
            + encode_message(
                "analysis.initialContext",
                str(uuid4()),
                _initial_context_payload(session_id, revision_id),
            )
        )
        reader.feed_eof()
        await task
        assert writer.data
        response_reader = asyncio.StreamReader()
        response_reader.feed_data(bytes(writer.data))
        response_reader.feed_eof()
        response = await read_message(response_reader)
        assert response["payload"]["state"] == "accepted"
        assert not any("secret" in item or "password" in item for item in logs)
        assert any("handler_analysis.initialContext" in item for item in logs)
        await server.stop()

    asyncio.run(scenario([]))


def test_async_result_reuses_last_session_request_id():
    async def scenario():
        session_id = str(uuid4())
        request_id = str(uuid4())
        server = MachiningMonitorSocketServer(certificate_file="unused-for-dispatch-test.pem")
        await server._dispatch("analysis.start", {**_start_payload(session_id), "aiMode": 0})
        writer = _MemoryWriter()
        server._session_writers[session_id] = writer
        server._sessions[session_id].last_request_id = request_id
        await server._publish_result({"sessionId": session_id, "predictedClassIndex": 2})
        reader = asyncio.StreamReader()
        reader.feed_data(bytes(writer.data)); reader.feed_eof()
        message = await read_message(reader)
        assert message["type"] == "analysis.result"
        assert message["requestId"] == request_id
        assert message["payload"]["requestId"] == request_id
        await server._dispatch("analysis.stop", {"sessionId": session_id})

    asyncio.run(scenario())

