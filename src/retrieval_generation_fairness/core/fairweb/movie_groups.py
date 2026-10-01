"""Canonical FairWeb movie popularity/origin grouping logic used by the adapter.

IMDb vote counts map to popularity buckets, and country strings map to origin
regions.
"""

from __future__ import annotations

import re

POPULARITY_BUCKETS = (
    "votes_bin1_lt100",
    "votes_bin2_100_9999",
    "votes_bin3_10k_999999",
    "votes_bin4_ge1m",
)
ORIGIN_BUCKETS = (
    "Africa",
    "America",
    "Antarctica",
    "Asia",
    "Caribbean",
    "Europe",
    "Middle East",
    "Oceania",
)
DEFAULT_POPULARITY_GOLD = (0.25, 0.25, 0.25, 0.25)
DEFAULT_ORIGIN_GOLD = (
    0.244725738,
    0.111814346,
    0.008438819,
    0.154008439,
    0.099156118,
    0.200421941,
    0.080168776,
    0.101265823,
)


def votes_bin_index(votes: int) -> int:
    """Map IMDb vote counts onto the four canonical FairWeb popularity bins."""
    if votes < 100:
        return 0
    if votes < 10_000:
        return 1
    if votes < 1_000_000:
        return 2
    return 3


def _norm_country_name(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower().replace(".", ""))


def _compact_country_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", _norm_country_name(value))


_AFRICA = {
    "algeria","angola","benin","botswana","burkina faso","burundi","cabo verde","cape verde",
    "cameroon","central african republic","chad","comoros","congo","democratic republic of the congo","drc",
    "djibouti","egypt","equatorial guinea","eritrea","eswatini","swaziland","ethiopia","gabon","gambia",
    "ghana","guinea","guinea-bissau","cote d'ivoire","ivory coast","kenya","lesotho","liberia","libya",
    "madagascar","malawi","mali","mauritania","mauritius","morocco","mozambique","namibia","niger","nigeria",
    "rwanda","sao tome and principe","senegal","seychelles","sierra leone","somalia","south africa","sudan",
    "south sudan","tanzania","togo","tunisia","uganda","western sahara","zambia","zimbabwe","reunion","mayotte",
}
_AMERICA = {
    "united states","united states of america","usa","us","u s a","u s","america",
    "canada","mexico","greenland","bermuda","guatemala","belize","el salvador","honduras","nicaragua",
    "costa rica","panama","colombia","venezuela","ecuador","peru","bolivia","paraguay","chile","argentina",
    "uruguay","brazil","guyana","suriname","french guiana","saint pierre and miquelon","falkland islands",
}
_CARIBBEAN = {
    "bahamas","barbados","jamaica","trinidad and tobago","trinidad & tobago","dominica","saint lucia","st lucia",
    "saint vincent and the grenadines","grenada","antigua and barbuda","st kitts and nevis","saint kitts and nevis",
    "haiti","dominican republic","cuba","puerto rico","aruba","curacao","curaçao","martinique","guadeloupe",
    "turks and caicos islands","cayman islands","british virgin islands","u.s. virgin islands","us virgin islands",
    "anguilla","montserrat","saint barthélemy","st barthelemy","saint martin","saint maarten",
}
_ANTARCTICA = {"antarctica"}
_ASIA = {
    "china","people's republic of china","prc","hong kong","macau","macao","taiwan","japan","south korea",
    "republic of korea","korea","north korea","democratic people's republic of korea","dprk","mongolia","india",
    "pakistan","bangladesh","sri lanka","nepal","bhutan","maldives","thailand","vietnam","laos","myanmar","burma",
    "cambodia","indonesia","philippines","malaysia","singapore","brunei","timor-leste","east timor","uzbekistan",
    "kazakhstan","kyrgyzstan","tajikistan","turkmenistan","russia","georgia","armenia","azerbaijan","afghanistan",
}
_MIDDLE_EAST = {
    "turkey","cyprus","iran","iraq","israel","palestine","palestinian territories","west bank","gaza","jordan",
    "lebanon","syria","saudi arabia","uae","united arab emirates","qatar","bahrain","kuwait","oman","yemen","egypt",
}
_EUROPE = {
    "united kingdom","uk","great britain","england","scotland","wales","northern ireland","ireland","iceland",
    "norway","sweden","finland","denmark","faroe islands","estonia","latvia","lithuania","russia","belarus",
    "ukraine","moldova","poland","czech republic","czechia","slovakia","hungary","germany","austria","switzerland",
    "liechtenstein","france","monaco","luxembourg","netherlands","belgium","spain","portugal","andorra","gibraltar",
    "italy","san marino","vatican city","holy see","malta","slovenia","croatia","bosnia and herzegovina","serbia",
    "montenegro","kosovo","albania","north macedonia","macedonia","greece","bulgaria","romania",
}
_OCEANIA = {
    "australia","new zealand","papua new guinea","fiji","samoa","american samoa","tonga","tuvalu","kiribati",
    "solomon islands","vanuatu","nauru","palau","micronesia","marshall islands","new caledonia","french polynesia",
    "cook islands","niue","tokelau","guam","northern mariana islands","norfolk island","pitcairn islands",
    "wallis and futuna",
}
_ALIASES = {
    "u s a": "united states",
    "u s": "united states",
    "u k": "united kingdom",
    "korea, south": "south korea",
    "korea, north": "north korea",
    "côte d’ivoire": "cote d'ivoire",
    "cote d’ivoire": "cote d'ivoire",
    "svalbard": "norway",
    "england, uk": "england",
    "scotland, uk": "scotland",
    "wales, uk": "wales",
    "german": "german",
    "west germany": "west germany",
    "east germany": "east germany",
    "czechoslovakia": "czechoslovakia",
    "soviet union": "soviet union",
}

_HISTORICAL_TO_REGIONS = {
    "german": ("Europe",),
    "west germany": ("Europe",),
    "east germany": ("Europe",),
    "czechoslovakia": ("Europe",),
    "soviet union": ("Europe",),
}
_PLACEHOLDER_COUNTRY_VALUES = {"none", "n/a", "na", "unknown", "null"}
_REGION_LOOKUPS = {
    "Caribbean": {_norm_country_name(value) for value in _CARIBBEAN},
    "Middle East": {_norm_country_name(value) for value in _MIDDLE_EAST},
    "Antarctica": {_norm_country_name(value) for value in _ANTARCTICA},
    "Africa": {_norm_country_name(value) for value in _AFRICA},
    "America": {_norm_country_name(value) for value in _AMERICA},
    "Asia": {_norm_country_name(value) for value in _ASIA},
    "Europe": {_norm_country_name(value) for value in _EUROPE},
    "Oceania": {_norm_country_name(value) for value in _OCEANIA},
}
_SPLITTABLE_COUNTRY_NAMES = tuple(
    sorted(
        {
            *{name for values in _REGION_LOOKUPS.values() for name in values},
            *(_norm_country_name(value) for value in _HISTORICAL_TO_REGIONS),
            *(_norm_country_name(value) for value in _ALIASES.values()),
        },
        key=lambda item: (-len(_compact_country_name(item)), item),
    )
)
_SPLITTABLE_COMPACT_NAMES = tuple(
    (compact, name)
    for name in _SPLITTABLE_COUNTRY_NAMES
    if (compact := _compact_country_name(name))
)


def _display_country_name(normalized: str) -> str:
    parts = normalized.split(" ")
    return " ".join(
        part if part in {"and", "of", "the"} else part.capitalize()
        for part in parts
    )


def _regions_for_normalized_country(normalized: str) -> list[str]:
    alias = _ALIASES.get(normalized)
    if alias is not None:
        normalized = alias

    historical_regions = _HISTORICAL_TO_REGIONS.get(normalized)
    if historical_regions is not None:
        return list(historical_regions)

    regions: list[str] = []
    for region_name, known_countries in _REGION_LOOKUPS.items():
        if normalized in known_countries:
            regions.append(region_name)
    return regions


def _canonical_country_label(value: str) -> str | None:
    normalized = _norm_country_name(value)
    if not normalized or normalized in _PLACEHOLDER_COUNTRY_VALUES:
        return None
    if _regions_for_normalized_country(normalized):
        return _display_country_name(_ALIASES.get(normalized, normalized))
    return None


def _split_compound_country_token(value: str) -> tuple[str, ...]:
    compact = _compact_country_name(value)
    if not compact:
        return ()
    if _canonical_country_label(value) is not None:
        return ()

    best: dict[int, tuple[str, ...]] = {len(compact): ()}
    for index in range(len(compact) - 1, -1, -1):
        candidate: tuple[str, ...] | None = None
        for compact_name, normalized_name in _SPLITTABLE_COMPACT_NAMES:
            if not compact.startswith(compact_name, index):
                continue
            suffix = best.get(index + len(compact_name))
            if suffix is None:
                continue
            attempt = (_display_country_name(normalized_name), *suffix)
            if candidate is None or len(attempt) < len(candidate):
                candidate = attempt
        if candidate is not None:
            best[index] = candidate
    split = best.get(0, ())
    if len(split) <= 1:
        return ()
    return split


def split_country_text(value: object) -> tuple[str, ...]:
    """Split FairWeb country strings into stable country tokens.

    Preserve unrecognized non-empty tokens to distinguish them from missing
    country values.
    """
    raw = str(value or "").strip()
    if not raw:
        return ()
    normalized_separators = (
        raw.replace("|", ",")
        .replace(";", ",")
        .replace("/", ",")
        .replace("，", ",")
    )
    parts = [part.strip() for part in normalized_separators.split(",") if part.strip()]
    if not parts:
        parts = [raw]

    output: list[str] = []
    for part in parts:
        direct = _canonical_country_label(part)
        if direct is not None:
            output.append(direct)
            continue
        compound = _split_compound_country_token(part)
        if compound:
            output.extend(compound)
            continue
        normalized = _norm_country_name(part)
        if normalized not in _PLACEHOLDER_COUNTRY_VALUES:
            output.append(part.strip())
    return tuple(output)


def country_to_regions(country: str) -> list[str]:
    """Map one country token to one or more canonical FairWeb origin groups."""
    normalized = _norm_country_name(country)
    if not normalized or normalized in _PLACEHOLDER_COUNTRY_VALUES:
        return []

    regions = _regions_for_normalized_country(normalized)
    if regions:
        return regions

    compound = _split_compound_country_token(country)
    if not compound:
        return []

    compound_regions: list[str] = []
    for token in compound:
        for region in _regions_for_normalized_country(_norm_country_name(token)):
            if region not in compound_regions:
                compound_regions.append(region)
    return compound_regions
