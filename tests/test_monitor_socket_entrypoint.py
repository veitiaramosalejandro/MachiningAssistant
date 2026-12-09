import main as application


def test_main_routes_monitor_socket_to_tls_server(monkeypatch, tmp_path):
    checkpoint = tmp_path / "cnn.pt"
    checkpoint.write_bytes(b"checkpoint")
    calls = []

    def fake_socket_main(argv):
        calls.append(argv)
        return 17

    monkeypatch.setattr("Integration.machining_monitor_socket.main", fake_socket_main)

    assert application.main([
        "--mode", "monitor-socket",
        "--model", "cnn",
        "--checkpoint", str(checkpoint),
        "--device", "cpu",
        "--host", "127.0.0.1",
        "--port", "7444",
        "--training-root", str(tmp_path / "captures"),
        "--threads", "2",
    ]) == 17
    assert calls == [[
        "--model", "cnn", "--checkpoint", str(checkpoint.resolve()), "--device", "cpu",
        "--host", "127.0.0.1", "--port", "7444",
        "--training-root", str((tmp_path / "captures").resolve()), "--threads", "2",
    ]]
