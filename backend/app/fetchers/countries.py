"""Country codes the store endpoints accept: ISO 3166-1 alpha-2, lower case (App Store and Play storefronts)."""

DEFAULT_COUNTRY = "us"
DEFAULT_LANG = "en"

# All 249 officially assigned ISO 3166-1 alpha-2 codes. A storefront that does not exist for a store simply
# returns no app (404 APP_NOT_FOUND), so the list is not narrowed per store.
ISO_COUNTRIES: frozenset[str] = frozenset(
    """
    ad ae af ag ai al am ao aq ar as at au aw ax az
    ba bb bd be bf bg bh bi bj bl bm bn bo bq br bs bt bv bw by bz
    ca cc cd cf cg ch ci ck cl cm cn co cr cu cv cw cx cy cz
    de dj dk dm do dz
    ec ee eg eh er es et
    fi fj fk fm fo fr
    ga gb gd ge gf gg gh gi gl gm gn gp gq gr gs gt gu gw gy
    hk hm hn hr ht hu
    id ie il im in io iq ir is it
    je jm jo jp
    ke kg kh ki km kn kp kr kw ky kz
    la lb lc li lk lr ls lt lu lv ly
    ma mc md me mf mg mh mk ml mm mn mo mp mq mr ms mt mu mv mw mx my mz
    na nc ne nf ng ni nl no np nr nu nz
    om
    pa pe pf pg ph pk pl pm pn pr ps pt pw py
    qa
    re ro rs ru rw
    sa sb sc sd se sg sh si sj sk sl sm sn so sr ss st sv sx sy sz
    tc td tf tg th tj tk tl tm tn to tr tt tv tw tz
    ua ug um us uy uz
    va vc ve vg vi vn vu
    wf ws
    ye yt
    za zm zw
    """.split()  # noqa: SIM905 -- one row per first letter keeps the 249 codes reviewable
)


def normalize_country(value: str) -> str | None:
    """Lower-case ISO code, or None when the value is not an ISO 3166-1 alpha-2 code."""
    code = value.strip().lower()
    return code if code in ISO_COUNTRIES else None
