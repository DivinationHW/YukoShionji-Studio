from __future__ import annotations

import argparse
import os


def main() -> None:
    parser = argparse.ArgumentParser(description="YukoShionji · 本地日语角色声学数据集工作站")
    parser.add_argument("--port", type=int, default=int(os.environ.get("YUKO_PORT", "8770")))
    parser.add_argument("--no-workers", action="store_true", help="仅启动 API/UI，不启动后台推理线程")
    parser.add_argument("--stop", action="store_true", help="通知运行中的本地服务安全退出")
    args = parser.parse_args()

    if args.stop:
        import httpx

        with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=10.0, trust_env=False) as client:
            resp = client.post("/api/v1/system/stop")
            resp.raise_for_status()
            print(resp.json().get("message", "已停止"))
        return

    from .config import Settings

    cfg = Settings(port=args.port)
    cfg.prepare()

    lock_file = (cfg.workspace / "server.lock").open("a+b")
    lock_file.seek(0, 2)
    if lock_file.tell() == 0:
        lock_file.write(b"0")
        lock_file.flush()
    lock_file.seek(0)
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock_file.close()
        raise SystemExit(f"工作台已在运行中：http://127.0.0.1:{args.port}")

    try:
        import uvicorn
        from .api import create_app

        app = create_app(cfg, start_workers=not args.no_workers)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port, log_level="info"))
        app.state.request_shutdown = lambda: setattr(server, "should_exit", True)
        print(f"YukoShionji 工作台已启动：http://127.0.0.1:{args.port}  (按 Ctrl+C 安全停止)", flush=True)
        server.run()
    finally:
        lock_file.close()


if __name__ == "__main__":
    main()
