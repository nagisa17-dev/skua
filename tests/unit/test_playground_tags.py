from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from skua.config import load_config
from skua.db.engine import connect
from skua.playground.app import create_app
from skua.playground.store import playground_dir, read_json, write_json_atomic
from skua.playground.tag_data import (
    SHIPPED_TAGS_PATH,
    load_categories,
    load_favorites,
    save_favorites,
    user_tags_path,
)
from skua.storage.local import LocalStorage

_REQUIRED_CATEGORIES = {
    "quality",
    "aesthetic_year",
    "lighting_render",
    "composition_camera",
    "negative_preset",
    "artist",
}


@pytest.fixture
def cfg(tmp_path: Path):
    return load_config(
        overrides={
            "paths": {"data_root": str(tmp_path / "data"), "db_path": str(tmp_path / "skua.db")}
        }
    )


@pytest.fixture
def tag_client(tmp_path: Path, cfg):
    db_path = Path(cfg.paths.db_path)
    connect(db_path).close()
    client = TestClient(create_app(db_path, LocalStorage(root=Path(cfg.paths.data_root)), cfg))
    yield client, cfg
    client.close()


# ------------------------------------------------------------------ store


def test_read_json_returns_the_default_for_a_missing_file(tmp_path):
    assert read_json(tmp_path / "nope.json", default=[]) == []


def test_read_json_returns_the_default_for_corrupt_json(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    assert read_json(path, default={"a": 1}) == {"a": 1}


def test_write_json_atomic_round_trips_and_leaves_no_tmp_files(tmp_path):
    path = tmp_path / "x.json"
    write_json_atomic(path, {"조합": ["가", "나"]})
    assert read_json(path, default=None) == {"조합": ["가", "나"]}
    assert [p.name for p in tmp_path.iterdir()] == ["x.json"]


def test_playground_dir_is_created_under_data_root(cfg):
    directory = playground_dir(cfg)
    assert directory.is_dir()
    assert directory == Path(cfg.paths.data_root) / "playground"


# ------------------------------------------------------------------ tag data


def test_shipped_tags_file_exists_and_has_every_required_category():
    raw = yaml.safe_load(SHIPPED_TAGS_PATH.read_text(encoding="utf-8"))
    ids = {c["id"] for c in raw["categories"]}
    assert ids >= _REQUIRED_CATEGORIES
    for category in raw["categories"]:
        assert category["label"], f"{category['id']} needs a Korean label"
        assert isinstance(category["tags"], list)


def test_load_categories_without_an_override_returns_the_shipped_set(cfg):
    categories = load_categories(cfg)
    assert {c.id for c in categories} >= _REQUIRED_CATEGORIES
    assert all(c.tags for c in categories if c.id != "artist")


def test_a_user_override_appends_to_a_shipped_category_without_dropping_anything(cfg):
    shipped = {c.id: list(c.tags) for c in load_categories(cfg)}
    user_tags_path(cfg).parent.mkdir(parents=True, exist_ok=True)
    user_tags_path(cfg).write_text(
        yaml.safe_dump(
            {
                "categories": [
                    {"id": "artist", "label": "화가", "tags": ["by my favourite painter"]}
                ]
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    merged = {c.id: c.tags for c in load_categories(cfg)}
    assert merged["artist"][: len(shipped["artist"])] == shipped["artist"]
    assert merged["artist"][-1] == "by my favourite painter"
    # every other category is untouched
    for cid, tags in shipped.items():
        if cid != "artist":
            assert merged[cid] == tags


def test_a_user_override_may_add_a_whole_new_category(cfg):
    user_tags_path(cfg).parent.mkdir(parents=True, exist_ok=True)
    user_tags_path(cfg).write_text(
        yaml.safe_dump(
            {"categories": [{"id": "mine", "label": "내 태그", "tags": ["foo"]}]},
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    merged = {c.id: c for c in load_categories(cfg)}
    assert merged["mine"].label == "내 태그"
    assert merged["mine"].tags == ["foo"]


def test_a_user_override_never_duplicates_a_shipped_tag(cfg):
    shipped_first = load_categories(cfg)[0]
    user_tags_path(cfg).parent.mkdir(parents=True, exist_ok=True)
    user_tags_path(cfg).write_text(
        yaml.safe_dump(
            {
                "categories": [
                    {
                        "id": shipped_first.id,
                        "label": shipped_first.label,
                        "tags": [shipped_first.tags[0]],
                    }
                ]
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    merged = {c.id: c.tags for c in load_categories(cfg)}[shipped_first.id]
    assert merged == shipped_first.tags
    assert len(merged) == len(set(merged))


def test_a_malformed_user_override_is_ignored_not_fatal(cfg):
    user_tags_path(cfg).parent.mkdir(parents=True, exist_ok=True)
    user_tags_path(cfg).write_text("categories: [unclosed\n", encoding="utf-8")
    assert {c.id for c in load_categories(cfg)} >= _REQUIRED_CATEGORIES


def test_default_palette_has_the_hand_safe_composition_category(cfg):
    categories = {c.id: c for c in load_categories(cfg)}
    assert "hand_safe" in categories
    category = categories["hand_safe"]
    assert category.label == "손 회피 구도"
    assert category.tags == [
        "arm behind head",
        "hands behind back",
        "hand on own hip",
        "arms crossed",
        "hand in pocket",
        "holding object",
        "hand up",
        "waving",
        "own hands together",
        "hands on lap",
        "adjusting hair",
    ]


def test_hand_safe_tags_still_merge_with_a_user_override(cfg):
    """Same merge contract as every other category: user tags append, order preserved,
    duplicates dropped."""
    user_tags_path(cfg).parent.mkdir(parents=True, exist_ok=True)
    user_tags_path(cfg).write_text(
        yaml.safe_dump(
            {
                "categories": [
                    {
                        "id": "hand_safe",
                        "label": "손 회피 구도",
                        "tags": ["hands in pockets", "waving"],
                    }
                ]
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    category = {c.id: c for c in load_categories(cfg)}["hand_safe"]
    assert category.tags[-1] == "hands in pockets"
    assert category.tags.count("waving") == 1


# ------------------------------------------------------------------ favourites


def test_favorites_start_empty_and_persist_across_calls(cfg):
    assert load_favorites(cfg) == []
    save_favorites(cfg, ["masterpiece", "by greg rutkowski"])
    assert load_favorites(cfg) == ["masterpiece", "by greg rutkowski"]


def test_save_favorites_dedupes_and_preserves_order(cfg):
    assert save_favorites(cfg, ["a", "b", "a"]) == ["a", "b"]


def test_save_favorites_strips_blank_entries(cfg):
    assert save_favorites(cfg, ["  a  ", "", "   ", "b"]) == ["a", "b"]


# ------------------------------------------------------------------ API


def test_api_tags_returns_categories_and_favorites(tag_client):
    client, _cfg = tag_client
    body = client.get("/api/tags").json()
    assert {c["id"] for c in body["categories"]} >= _REQUIRED_CATEGORIES
    assert body["favorites"] == []
    for category in body["categories"]:
        assert set(category) == {"id", "label", "tags"}


def test_post_favorites_persists_and_is_visible_on_the_next_get(tag_client):
    client, _cfg = tag_client
    posted = client.post("/api/tags/favorites", json={"tags": ["masterpiece", "1girl"]})
    assert posted.status_code == 200
    assert posted.json()["favorites"] == ["masterpiece", "1girl"]
    assert client.get("/api/tags").json()["favorites"] == ["masterpiece", "1girl"]


@pytest.mark.parametrize(
    "body", [{"tags": "notalist"}, {"tags": [1, 2]}, {}, {"tags": ["x"] * 201}]
)
def test_post_favorites_rejects_bad_bodies_with_422(tag_client, body):
    client, _cfg = tag_client
    assert client.post("/api/tags/favorites", json=body).status_code == 422
