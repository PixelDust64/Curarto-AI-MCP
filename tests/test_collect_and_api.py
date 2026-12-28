"""Testes automatizados de workspace, classificador de links, cookies,
detecção de bloqueio, ingestão/dedup SHA-256 e rotas FastAPI.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

os.environ["CURATOR_SKIP_TOOL_UPDATE"] = "1"

from curator.app import create_app  # noqa: E402
from curator.collect.block_detector import diagnose_output  # noqa: E402
from curator.collect.classifier import classify_url, extract_raw_urls  # noqa: E402


def test_url_extraction_and_segmentation() -> None:
    sample = """
    Artistas e threads:
    - https://fxtwitter.com/some_artist
    - https://x.com/some_artist/status/1899999999999?s=20&t=abc
    - https://www.instagram.com/furry_painter/?igsh=xyz
    - https://www.instagram.com/p/C9abcDEF/
    - https://www.instagram.com/stories/furry_painter/
    - https://old.reddit.com/r/furry/comments/1abcde/my_new_art/
    - https://www.reddit.com/r/art/
    - https://www.reddit.com/user/cool_creator
    - https://bsky.app/profile/artist.bsky.social
    - https://e621.net/posts?tags=wolf+solo
    - https://danbooru.donmai.us/posts/7654321
    - booru://gelbooru/1girl+solo
    """
    urls = extract_raw_urls(sample)
    assert len(urls) == 12

    c_x_prof = classify_url(urls[0])
    assert c_x_prof.platform == "x" and c_x_prof.kind == "profile"
    assert c_x_prof.normalized_url == "https://x.com/some_artist"

    c_x_post = classify_url(urls[1])
    assert c_x_post.platform == "x" and c_x_post.kind == "post"
    assert "s=" not in c_x_post.normalized_url

    c_ig_prof = classify_url(urls[2])
    assert c_ig_prof.platform == "instagram" and c_ig_prof.kind == "profile"

    c_ig_post = classify_url(urls[3])
    assert c_ig_post.platform == "instagram" and c_ig_post.kind == "post"

    c_ig_story = classify_url(urls[4])
    assert c_ig_story.platform == "instagram" and c_ig_story.kind == "stories"

    c_rd_thread = classify_url(urls[5])
    assert c_rd_thread.platform == "reddit" and c_rd_thread.kind == "thread"

    c_rd_sub = classify_url(urls[6])
    assert c_rd_sub.platform == "reddit" and c_rd_sub.kind == "subreddit"

    c_rd_user = classify_url(urls[7])
    assert c_rd_user.platform == "reddit" and c_rd_user.kind == "profile"

    c_bsky = classify_url(urls[8])
    assert c_bsky.platform == "bluesky" and c_bsky.kind == "profile"

    c_e621 = classify_url(urls[9])
    assert c_e621.platform == "e621" and c_e621.engine == "booru" and c_e621.kind == "tag_search"

    c_dan_post = classify_url(urls[10])
    assert c_dan_post.platform == "danbooru" and c_dan_post.kind == "post"

    c_gel = classify_url(urls[11])
    assert c_gel.platform == "gelbooru" and c_gel.engine == "booru"

    # Pexels (busca, localizado pt-br, coleção, fotógrafo e foto individual) + outros sites do gallery-dl
    c_px_pt = classify_url("https://www.pexels.com/pt-br/procurar/cyberpunk/")
    assert c_px_pt.platform == "pexels" and c_px_pt.kind == "search"
    assert c_px_pt.normalized_url == "https://www.pexels.com/search/cyberpunk/"

    c_px_col = classify_url("https://www.pexels.com/collections/nature-a1b2c3/")
    assert c_px_col.platform == "pexels" and c_px_col.kind == "collection"

    c_px_user = classify_url("https://www.pexels.com/@some-photographer-12345/")
    assert c_px_user.platform == "pexels" and c_px_user.kind == "profile"

    c_px_photo = classify_url("https://www.pexels.com/photo/sunset-over-hills-987654/")
    assert c_px_photo.platform == "pexels" and c_px_photo.kind == "post"

    c_cara_prof = classify_url("https://cara.app/some_illustrator/portfolio")
    assert c_cara_prof.platform == "cara" and c_cara_prof.kind == "profile"

    c_cara_post = classify_url("https://cara.app/post/123e4567-e89b-12d3")
    assert c_cara_post.platform == "cara" and c_cara_post.kind == "post"

    c_ib_prof = classify_url("https://inkbunny.net/furry_artist")
    assert c_ib_prof.platform == "inkbunny" and c_ib_prof.kind == "profile"

    c_ib_sub = classify_url("https://inkbunny.net/s/3216549")
    assert c_ib_sub.platform == "inkbunny" and c_ib_sub.kind == "post"

    # Pawchive (perfil, post, busca e favoritos)
    c_pw_user = classify_url("https://pawchive.pw/patreon/user/123456")
    assert c_pw_user.platform == "pawchive" and c_pw_user.kind == "profile" and c_pw_user.identifier == "patreon/123456"

    c_pw_post = classify_url("https://pawchive.pw/fanbox/user/999/post/888777")
    assert c_pw_post.platform == "pawchive" and c_pw_post.kind == "post"

    c_pw_fav = classify_url("https://pawchive.pw/favorites")
    assert c_pw_fav.platform == "pawchive" and c_pw_fav.kind == "collection" and c_pw_fav.auth_hint == "required"

    c_pw_posts = classify_url("https://pawchive.pw/posts?q=wolf")
    assert c_pw_posts.platform == "pawchive" and c_pw_posts.kind == "search"


def test_block_detector_classifications() -> None:
    d_cap = diagnose_output("[instagram][error] HttpError: 400 Bad Request - challenge_required")
    assert d_cap.kind == "captcha" and d_cap.pause_platform is True and d_cap.retryable is False

    d_429 = diagnose_output("[twitter][error] HttpError: '429 Too Many Requests'")
    assert d_429.kind == "rate_limit" and d_429.retryable is True

    d_auth = diagnose_output("[instagram][error] login_required: please log in")
    assert d_auth.kind == "auth" and d_auth.rotate_credential is True

    d_404 = diagnose_output("[twitter][error] 404 Not Found: User not found")
    assert d_404.kind == "not_found" and d_404.retryable is False


def test_api_workspace_credentials_and_ingestion(tmp_path: Path) -> None:
    ws_dir = tmp_path / "ws"
    app = create_app(ws_dir)
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["ok"] is True

        # Verifica criação das subdivisões do workspace
        for sub in ("sandbox", "captures", "annotations", "state", "subsets", "archives", "secrets"):
            assert (ws_dir / sub).is_dir()

        # Testa os 9 adaptadores booru
        boorus = client.get("/api/booru/sources").json()["sources"]
        for expected in ("e621", "e926", "danbooru", "gelbooru", "safebooru", "rule34", "konachan", "yandere", "generic-json"):
            assert expected in boorus

        # Adiciona cookie JSON para o X (faltando ct0 -> warning; completo -> valid)
        partial_cookies = json.dumps([
            {"domain": ".x.com", "name": "auth_token", "value": "tok123", "expirationDate": 4102444800}
        ])
        rc1 = client.post("/api/credentials", json={
            "platform": "x", "name": "conta-incompleta", "cred_type": "cookies_file", "cookies_text": partial_cookies
        })
        assert rc1.status_code == 200
        assert rc1.json()["credential"]["status"] == "warning"

        full_cookies = json.dumps([
            {"domain": ".x.com", "name": "auth_token", "value": "tok123", "expirationDate": 4102444800},
            {"domain": ".x.com", "name": "ct0", "value": "csrf456", "expirationDate": 4102444800},
        ])
        rc2 = client.post("/api/credentials", json={
            "platform": "x", "name": "conta-principal", "cred_type": "cookies_file", "priority": 10, "cookies_text": full_cookies
        })
        assert rc2.status_code == 200
        assert rc2.json()["credential"]["status"] == "valid"

        # Testa ingestão direta e deduplicação exata entre duas origens (repost)
        ctx = app.state.ctx
        st1 = ws_dir / "sandbox" / "manual_1"
        st1.mkdir(parents=True)
        img_path = st1 / "obra1.png"
        Image.new("RGB", (256, 128), color=(40, 120, 200)).save(img_path)
        Path(str(img_path) + ".json").write_text(json.dumps({
            "author": {"name": "wolf_artist"}, "tweet_id": "111", "content": "Nova arte!", "tags": ["furry", "wolf"]
        }), encoding="utf-8")

        stats1 = ctx.ingestor.ingest_staging_dir(st1, platform="x", source_url="https://x.com/wolf_artist")
        assert stats1["new_assets"] == 1 and stats1["duplicate_assets"] == 0

        # Mesma imagem exata vinda de outra postagem -> não duplica asset, mas adiciona 2ª origem
        st2 = ws_dir / "sandbox" / "manual_2"
        st2.mkdir(parents=True)
        img_path2 = st2 / "repost.png"
        Image.new("RGB", (256, 128), color=(40, 120, 200)).save(img_path2)
        Path(str(img_path2) + ".json").write_text(json.dumps({
            "username": "wolf_artist_alt", "post_id": "222", "description": "Repost no Bluesky"
        }), encoding="utf-8")

        stats2 = ctx.ingestor.ingest_staging_dir(st2, platform="bluesky", source_url="https://bsky.app/profile/wolf")
        assert stats2["new_assets"] == 0 and stats2["duplicate_assets"] == 1

        # Arquivos não-imagem/vídeo (.psd, .zip) vão para <perfil>/sandbox/ sem se perder
        st3 = ws_dir / "sandbox" / "manual_pawchive"
        st3.mkdir(parents=True)
        psd_path = st3 / "artwork_layers.psd"
        psd_path.write_bytes(b"8BPS\x00\x01FAKE_PSD_DATA")
        Path(str(psd_path) + ".json").write_text(json.dumps({
            "user": "5163822", "username": "Melowh", "id": "176670955"
        }), encoding="utf-8")
        zip_path = st3 / "pack_extras.zip"
        zip_path.write_bytes(b"PK\x03\x04FAKE_ZIP_DATA")
        Path(str(zip_path) + ".json").write_text(json.dumps({
            "user": "5163822", "username": "Melowh", "id": "176670955"
        }), encoding="utf-8")

        stats3 = ctx.ingestor.ingest_staging_dir(st3, platform="pawchive", source_url="https://pawchive.pw/patreon/user/5163822")
        assert stats3["sandbox_files"] == 2
        profile_sandbox = ws_dir / "library" / "raw" / "pawchive" / "Melowh" / "sandbox"
        assert profile_sandbox.is_dir()
        assert len(list(profile_sandbox.glob("*.psd"))) == 1
        assert len(list(profile_sandbox.glob("*.zip"))) == 1

        assets = client.get("/api/assets").json()
        assert assets["total"] == 1
        asset_id = assets["items"][0]["id"]
        assert assets["items"][0]["origin_count"] == 2

        detail = client.get(f"/api/assets/{asset_id}").json()
        assert len(detail["origins"]) == 2

        # Criação de subset
        sub = client.post("/api/subsets", json={"name": "selecionados_v1", "asset_ids": [asset_id]}).json()
        assert sub["subset"]["count"] == 1
        assert (ws_dir / "subsets" / "selecionados_v1" / "manifest.json").exists()

        # Persistência do aceite do disclaimer
        s_init = client.get("/api/settings").json()
        assert s_init["disclaimer"]["accepted"] is False
        s_upd = client.patch("/api/settings", json={"disclaimer": {"accepted": True, "accepted_at": "2026-11-28T00:00:00Z"}}).json()
        assert s_upd["disclaimer"]["accepted"] is True

        # Endpoint consolidado de Dashboard
        dash = client.get("/api/dashboard").json()
        assert dash["counts"]["total_assets"] == 1
        assert dash["disk"]["total"] > 0
        assert len(dash["recent_assets"]) == 1

        # Salvar preset de intervalo aleatório por site (ex.: 0.5–1.5s ou 0s sem espera)
        rp = client.patch("/api/platforms/x", json={
            "sleep_request": [0.5, 1.5],
            "sleep_item": [0.5, 1.5],
            "default_max_items": 250,
        }).json()
        x_entry = next(p for p in rp["platforms"] if p["platform"] == "x")
        assert x_entry["sleep_request"] == [0.5, 1.5]
        assert x_entry["default_max_items"] == 250

        # Catálogo ao vivo de extratores do gallery-dl inclui pexels
        exts = client.get("/api/extractors?q=pexels").json()
        assert exts["total_categories"] > 200
        assert any(it["category"] == "pexels" for it in exts["items"])
