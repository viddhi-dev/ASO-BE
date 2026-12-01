"""Parsing pasted store links and IDs: every accepted and rejected shape (no URL is ever fetched)."""

import pytest

from app.fetchers.links import AppInputError, AppReference, is_valid_app_id, looks_like_url, parse_app_input


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "https://apps.apple.com/us/app/calm-sleep-meditation/id571800810",
            AppReference("appStore", "id", "571800810", "us"),
        ),
        (
            "https://apps.apple.com/gb/app/calm/id571800810?platform=iphone",
            AppReference("appStore", "id", "571800810", "gb"),
        ),
        ("https://apps.apple.com/app/id571800810", AppReference("appStore", "id", "571800810")),
        ("https://itunes.apple.com/us/app/calm/id571800810?mt=8", AppReference("appStore", "id", "571800810", "us")),
        ("https://itunes.apple.com/app/id571800810", AppReference("appStore", "id", "571800810")),
        # Common variants: no slug, no country, upper-case host and country, no scheme, http, trailing slash.
        ("https://apps.apple.com/de/app/id571800810", AppReference("appStore", "id", "571800810", "de")),
        ("https://APPS.APPLE.COM/FR/app/calm/id571800810/", AppReference("appStore", "id", "571800810", "fr")),
        ("apps.apple.com/us/app/calm/id571800810", AppReference("appStore", "id", "571800810", "us")),
        ("http://apps.apple.com/app/id571800810#reviews", AppReference("appStore", "id", "571800810")),
        ("  https://apps.apple.com/app/id571800810  ", AppReference("appStore", "id", "571800810")),
        (
            "https://play.google.com/store/apps/details?id=com.calm.android",
            AppReference("play", "package", "com.calm.android"),
        ),
        (
            "https://play.google.com/store/apps/details?id=com.calm.android&hl=en&gl=GB",
            AppReference("play", "package", "com.calm.android", "gb"),
        ),
        (
            "play.google.com/store/apps/details?hl=de&id=com.calm.android&pli=1",
            AppReference("play", "package", "com.calm.android"),
        ),
    ],
)
def test_accepted_links(text: str, expected: AppReference) -> None:
    # The store argument is ignored for links: the link names its own store.
    assert parse_app_input(text, "play") == expected
    assert parse_app_input(text, None) == expected


@pytest.mark.parametrize(
    "text",
    [
        "https://apps.apple.com.evil.example/us/app/calm/id571800810",
        "https://evil.example/apps.apple.com/us/app/calm/id571800810",
        "https://evil.example/?u=https://apps.apple.com/app/id571800810",
        "https://user@apps.apple.com/app/id571800810",
        "https://apps.apple.com:8443/app/id571800810",
        "ftp://apps.apple.com/app/id571800810",
        "javascript://apps.apple.com/app/id571800810",
        "https://apps.apple.com/us/developer/calm/id571800807x",
        "https://apps.apple.com/us/developer/calm-com/id571800807",
        "https://apps.apple.com/us/app/calm",
        "https://apps.apple.com/us/app/calm/id1234567890123",  # longer than any App Store ID
        "https://apps.apple.com/usa/app/calm/id571800810",
        "https://play.google.com/store/apps/details",
        "https://play.google.com/store/apps/details?id=",
        "https://play.google.com/store/apps/details?id=calm",
        "https://play.google.com/store/apps/details?id=com.calm.android;drop",
        "https://play.google.com/store/apps/dev?id=123",
        "https://play.google.com/store/search?q=calm",
        "https://play.google.com.evil.example/store/apps/details?id=com.calm.android",
        "https://127.0.0.1/store/apps/details?id=com.calm.android",
        "https://[::1]/app/id571800810",
        "https://[not-an-ip/app/id1",
        "https://apps.apple.com:notaport/app/id1",
    ],
)
def test_rejected_links(text: str) -> None:
    with pytest.raises(AppInputError) as caught:
        parse_app_input(text, "appStore")
    assert caught.value.type == "unsupported_link"


def test_country_in_link_must_be_a_real_code() -> None:
    assert parse_app_input("https://apps.apple.com/xx/app/calm/id571800810", None).country is None
    assert parse_app_input("https://play.google.com/store/apps/details?id=a.b&gl=zz", None).country is None


@pytest.mark.parametrize(
    ("text", "store", "expected"),
    [
        ("571800810", "appStore", AppReference("appStore", "id", "571800810")),
        ("id571800810", "appStore", AppReference("appStore", "id", "571800810")),
        ("com.calm.calmapp", "appStore", AppReference("appStore", "bundleId", "com.calm.calmapp")),
        ("com.example.my-app", "appStore", AppReference("appStore", "bundleId", "com.example.my-app")),
        ("com.calm.android", "play", AppReference("play", "package", "com.calm.android")),
        ("com.example.my_app2", "play", AppReference("play", "package", "com.example.my_app2")),
    ],
)
def test_ids_need_the_store(text: str, store: str, expected: AppReference) -> None:
    assert parse_app_input(text, store) == expected  # type: ignore[arg-type]  # literal from parametrize


def test_bare_id_without_store_is_rejected() -> None:
    with pytest.raises(AppInputError) as caught:
        parse_app_input("com.calm.android", None)
    assert caught.value.type == "store_required"


@pytest.mark.parametrize(
    ("text", "store"),
    [
        ("calm", "appStore"),
        ("calm", "play"),
        ("571800810", "play"),  # Play has no numeric IDs
        ("com.example.my-app", "play"),  # hyphens are not valid in a package name
        ("1.2", "play"),
        ("12345678901234", "appStore"),
        ("sleep app", "appStore"),
    ],
)
def test_invalid_ids(text: str, store: str) -> None:
    with pytest.raises(AppInputError) as caught:
        parse_app_input(text, store)  # type: ignore[arg-type]  # literal from parametrize
    assert caught.value.type == "invalid_app_id"


def test_url_detection() -> None:
    assert looks_like_url("apps.apple.com/app/id1")
    assert looks_like_url("x?y")
    assert not looks_like_url("com.calm.android")


def test_app_id_shapes() -> None:
    assert is_valid_app_id("appStore", "571800810")
    assert not is_valid_app_id("appStore", "com.calm.calmapp")
    assert not is_valid_app_id("appStore", "١٢")  # Arabic-Indic digits are not ASCII digits
    assert is_valid_app_id("play", "com.calm.android")
    assert not is_valid_app_id("play", "571800810")
