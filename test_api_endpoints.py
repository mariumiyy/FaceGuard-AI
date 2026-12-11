"""End-to-end FastAPI backend & React SPA integration tests."""

import asyncio
from pathlib import Path
import httpx

import config
from src.api.server import create_app


def test_api_health_dashboard_auth_settings_and_spa(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "api_test.db")

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Health check
            r_health = await client.get("/api/health")
            assert r_health.status_code == 200
            health = r_health.json()
            assert health["status"] == "ok"
            assert health["lbp_trained"] is True

            # 2. Dashboard loads cleanly
            r_dash = await client.get("/api/dashboard")
            assert r_dash.status_code == 200
            assert "counts" in r_dash.json()

            # 3. Admin Login + RBAC check
            r_login = await client.post(
                "/api/auth/login",
                json={"username": config.DEFAULT_ADMIN_USERNAME, "password": config.DEFAULT_ADMIN_PASSWORD},
            )
            assert r_login.status_code == 200
            token = r_login.json()["token"]
            headers = {"Authorization": f"Bearer {token}"}

            r_me = await client.get("/api/auth/me", headers=headers)
            assert r_me.status_code == 200
            assert r_me.json()["role"] == "admin"

            # 4. Settings persistence via API
            r_put = await client.put(
                "/api/settings",
                json={
                    "recognition_threshold": 0.62,
                    "review_threshold": 0.46,
                    "ear_threshold": 0.21,
                    "lbp_threshold": 0.50,
                    "min_detection_prob": 0.80,
                    "retention_days": 120,
                },
                headers=headers,
            )
            assert r_put.status_code == 200
            assert abs(r_put.json()["settings"]["recognition_threshold"] - 0.62) < 1e-4

            # 5. Courses & Logs (Admin protected)
            r_course = await client.post(
                "/api/courses",
                json={"course_code": "CS-401", "course_name": "Artificial Intelligence", "instructor": "Dr. Ali"},
            )
            assert r_course.status_code == 200
            assert len((await client.get("/api/courses")).json()["courses"]) == 1

            assert (await client.get("/api/logs")).status_code == 403
            assert (await client.get("/api/logs", headers=headers)).status_code == 200

            # 6. Built React SPA index served at root
            if (config.BASE_DIR / "frontend" / "dist" / "index.html").exists():
                r_root = await client.get("/")
                assert r_root.status_code == 200
                assert "FaceGuard" in r_root.text

    asyncio.run(_run())
