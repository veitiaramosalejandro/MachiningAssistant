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
    assert "[redacted]" in output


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

