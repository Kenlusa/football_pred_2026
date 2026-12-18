"""Canonical team-name normalization and cross-source fuzzy matching."""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

from rapidfuzz import fuzz, process

# Curated aliases -> normalized lowercase tokens for tricky European club names
TEAM_ALIASES: dict[str, str] = {
    # England
    "man united": "manchester united",
    "man utd": "manchester united",
    "manchester utd": "manchester united",
    "man city": "manchester city",
    "spurs": "tottenham hotspur",
    "tottenham": "tottenham hotspur",
    "wolves": "wolverhampton wanderers",
    "wolverhampton": "wolverhampton wanderers",
    "west brom": "west bromwich albion",
    "nottm forest": "nottingham forest",
    "nott'm forest": "nottingham forest",
    "sheffield utd": "sheffield united",
    "sheffield wed": "sheffield wednesday",
    "qpr": "queens park rangers",
    "brighton": "brighton hove albion",
    "brighton & hove albion": "brighton hove albion",
    "west ham": "west ham united",
    "newcastle": "newcastle united",
    "leicester": "leicester city",
    "leeds": "leeds united",
    "norwich": "norwich city",
    "cardiff": "cardiff city",
    "swansea": "swansea city",
    "stoke": "stoke city",
    "hull": "hull city",
    "coventry": "coventry city",
    "ipswich": "ipswich town",
    "luton": "luton town",
    "huddersfield": "huddersfield town",
    "bournemouth": "afc bournemouth",
    "afc bournemouth": "afc bournemouth",
    "blackburn": "blackburn rovers",
    "bolton": "bolton wanderers",
    "preston": "preston north end",
    "birmingham": "birmingham city",
    "bristol city": "bristol city",
    "derby": "derby county",
    "charlton": "charlton athletic",
    "rotherham": "rotherham united",
    "peterborough": "peterborough united",
    "wycombe": "wycombe wanderers",
    "plymouth": "plymouth argyle",
    "oxford": "oxford united",
    "wigan": "wigan athletic",
    # Spain
    "ath madrid": "atletico madrid",
    "atletico": "atletico madrid",
    "ath bilbao": "athletic bilbao",
    "athletic club": "athletic bilbao",
    "betis": "real betis",
    "sociedad": "real sociedad",
    "espanol": "espanyol",
    "rcd espanyol": "espanyol",
    "celta": "celta vigo",
    "rc celta": "celta vigo",
    "vallecano": "rayo vallecano",
    "alaves": "deportivo alaves",
    "valladolid": "real valladolid",
    "cadiz": "cadiz cf",
    "granada": "granada cf",
    "la coruna": "deportivo la coruna",
    "sporting gijon": "sporting gijon",
    "sp gijon": "sporting gijon",
    "zaragoza": "real zaragoza",
    # Germany
    "bayern munich": "bayern munchen",
    "fc bayern munchen": "bayern munchen",
    "bayern": "bayern munchen",
    "dortmund": "borussia dortmund",
    "bvb": "borussia dortmund",
    "m gladbach": "borussia monchengladbach",
    "m'gladbach": "borussia monchengladbach",
    "monchengladbach": "borussia monchengladbach",
    "gladbach": "borussia monchengladbach",
    "leverkusen": "bayer leverkusen",
    "bayer 04 leverkusen": "bayer leverkusen",
    "ein frankfurt": "eintracht frankfurt",
    "frankfurt": "eintracht frankfurt",
    "rb leipzig": "rb leipzig",
    "rasenballsport leipzig": "rb leipzig",
    "fc koln": "koln",
    "1 fc koln": "koln",
    "cologne": "koln",
    "hertha": "hertha berlin",
    "hertha bsc": "hertha berlin",
    "mainz": "mainz 05",
    "fsv mainz 05": "mainz 05",
    "schalke": "schalke 04",
    "fc schalke 04": "schalke 04",
    "freiburg": "sc freiburg",
    "hoffenheim": "tsg hoffenheim",
    "stuttgart": "vfb stuttgart",
    "wolfsburg": "vfl wolfsburg",
    "bochum": "vfl bochum",
    "werder bremen": "werder bremen",
    "union berlin": "union berlin",
    "heidenheim": "fc heidenheim",
    "st pauli": "st pauli",
    "bielefeld": "arminia bielefeld",
    "dusseldorf": "fortuna dusseldorf",
    "greuther furth": "greuther furth",
    "paderborn": "sc paderborn",
    "darmstadt": "sv darmstadt 98",
    "hamburg": "hamburger sv",
    "hsv": "hamburger sv",
    "nurnberg": "nurnberg",
    "hannover": "hannover 96",
    "ingolstadt": "fc ingolstadt",
    "kiel": "holstein kiel",
    # Italy
    "inter": "inter milan",
    "internazionale": "inter milan",
    "fc internazionale milano": "inter milan",
    "milan": "ac milan",
    "juve": "juventus",
    "roma": "as roma",
    "lazio": "ss lazio",
    "napoli": "ssc napoli",
    "verona": "hellas verona",
    "atalanta": "atalanta bergamo",
    "atalanta bc": "atalanta bergamo",
    "spal": "spal",
    "parma": "parma calcio",
    "como": "como 1907",
    # France
    "paris sg": "paris saint germain",
    "psg": "paris saint germain",
    "paris saint-germain": "paris saint germain",
    "st etienne": "saint etienne",
    "as saint etienne": "saint etienne",
    "lyon": "olympique lyon",
    "olympique lyonnais": "olympique lyon",
    "marseille": "olympique marseille",
    "olympique de marseille": "olympique marseille",
    "clermont": "clermont foot",
    "reims": "stade reims",
    "rennes": "stade rennais",
    "brest": "stade brestois",
    "nice": "ogc nice",
    "monaco": "as monaco",
    "lille": "losc lille",
    "strasbourg": "rc strasbourg",
    "lens": "rc lens",
    "nantes": "fc nantes",
    "toulouse": "toulouse fc",
    "montpellier": "montpellier hsc",
    "bordeaux": "girondins bordeaux",
    "auxerre": "aj auxerre",
    "angers": "angers sco",
    "le havre": "le havre ac",
    "lorient": "fc lorient",
    "metz": "fc metz",
    "troyes": "es troyes ac",
    # Netherlands
    "psv": "psv eindhoven",
    "psv eindhoven": "psv eindhoven",
    "az": "az alkmaar",
    "az alkmaar": "az alkmaar",
    "feyenoord": "feyenoord rotterdam",
    "ajax": "ajax amsterdam",
    "for sittard": "fortuna sittard",
    "go ahead eagles": "go ahead eagles",
    "sparta rotterdam": "sparta rotterdam",
    "pec zwolle": "pec zwolle",
    "zwolle": "pec zwolle",
    "den haag": "ado den haag",
    "graafschap": "de graafschap",
    "waalwijk": "rkc waalwijk",
    "cambuur": "sc cambuur",
    "heerenveen": "sc heerenveen",
    "twente": "fc twente",
    "utrecht": "fc utrecht",
    "groningen": "fc groningen",
    "vitesse": "vitesse arnhem",
    "heracles": "heracles almelo",
    "nec": "nec nijmegen",
    "nijmegen": "nec nijmegen",
    "nac breda": "nac breda",
    "breda": "nac breda",
    "willem ii": "willem ii",
    # Portugal
    "sp lisbon": "sporting cp",
    "sporting lisbon": "sporting cp",
    "sporting": "sporting cp",
    "porto": "fc porto",
    "benfica": "sl benfica",
    "sl benfica": "sl benfica",
    "sp braga": "sc braga",
    "braga": "sc braga",
    "guimaraes": "vitoria guimaraes",
    "vitoria sc": "vitoria guimaraes",
    "setubal": "vitoria setubal",
    "boavista": "boavista fc",
    "famalicao": "fc famalicao",
    "gil vicente": "gil vicente fc",
    "maritimo": "cs maritimo",
    "pacos ferreira": "pacos de ferreira",
    "ferreira": "pacos de ferreira",
    "rio ave": "rio ave fc",
    "arouca": "fc arouca",
    "estoril": "estoril praia",
    "portimonense": "portimonense sc",
    "santa clara": "cd santa clara",
    "chaves": "gd chaves",
    "vizela": "fc vizela",
    "casa pia": "casa pia ac",
    "moreirense": "moreirense fc",
    "farense": "sc farense",
    "avs": "avs futebol",
    # Belgium
    "club brugge": "club brugge",
    "brugge": "club brugge",
    "anderlecht": "rsc anderlecht",
    "standard": "standard liege",
    "genk": "krc genk",
    "gent": "kaa gent",
    "antwerp": "royal antwerp",
    "st truiden": "sint truidense",
    "st. gilloise": "union saint gilloise",
    "union sg": "union saint gilloise",
    "charleroi": "sporting charleroi",
    "mechelen": "kv mechelen",
    "kortrijk": "kv kortrijk",
    "oostende": "kv oostende",
    "cercle brugge": "cercle brugge",
    "oh leuven": "oud heverlee leuven",
    "westerlo": "kvc westerlo",
    "waregem": "zulte waregem",
    "zulte waregem": "zulte waregem",
    "eupen": "kas eupen",
    "beerschot": "beerschot va",
    # Turkey
    "buyuksehyr": "istanbul basaksehir",
    "basaksehir": "istanbul basaksehir",
    "karagumruk": "fatih karagumruk",
    "galatasaray": "galatasaray",
    "fenerbahce": "fenerbahce",
    "besiktas": "besiktas",
    "trabzonspor": "trabzonspor",
    "adana demirspor": "adana demirspor",
    "gaziantep": "gaziantep fk",
    "sivasspor": "sivasspor",
    "kasimpasa": "kasimpasa",
    "antalyaspor": "antalyaspor",
    "alanyaspor": "alanyaspor",
    "konyaspor": "konyaspor",
    "kayserispor": "kayserispor",
    "rizespor": "caykur rizespor",
    "samsunspor": "samsunspor",
    "eyupspor": "eyupspor",
    "goztepe": "goztepe",
    "hatayspor": "hatayspor",
    "ankaragucu": "mke ankaragucu",
    "bodrumspor": "bodrum fk",
    # Scotland
    "celtic": "celtic",
    "rangers": "rangers",
    "hearts": "heart of midlothian",
    "hibernian": "hibernian",
    "aberdeen": "aberdeen",
    "motherwell": "motherwell",
    "st mirren": "st mirren",
    "st johnstone": "st johnstone",
    "kilmarnock": "kilmarnock",
    "dundee united": "dundee united",
    "dundee": "dundee",
    "ross county": "ross county",
    "livingston": "livingston",
    "partick": "partick thistle",
    "hamilton": "hamilton academical",
    "inverness c": "inverness ct",
}

_STRIP_TOKENS = {
    "fc", "cf", "afc", "sc", "ac", "as", "ss", "ssc", "sv", "bv", "vfb", "vfl",
    "tsg", "fsv", "bsc", "rc", "rcd", "cd", "ud", "sd", "gd", "cs", "cp", "sl",
    "krc", "kaa", "rsc", "kv", "kvc", "kas", "sk", "fk", "jk", "bk", "if",
    "de", "la", "el", "the", "calcio", "1", "04", "05", "07", "98", "96", "1899",
    "1907", "1909", "1919", "1920", "1921", "1925", "1936", "club", "sporting",
    "futebol", "clube", "sports", "association", "football", "athletic",
    "real", "borussia", "olympique", "stade", "atletico", "eintracht",
}


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", str(text))
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def normalize_team_name(name: str) -> str:
    """Clean, lowercase, de-accent, and resolve well-known club aliases."""
    if not isinstance(name, str) or not name.strip():
        return ""
    s = _strip_accents(name).lower().strip()
    # Replace punctuation with spaces
    s = s.replace("&", " ").replace("'", " ").replace("-", " ").replace(".", " ")
    s = re.sub(r"[^a-z0-9\s]", "", s)
    s = re.sub(r"\s+", " ", s).strip()

    if s in TEAM_ALIASES:
        return TEAM_ALIASES[s]

    # Also check stripped of common prefix/suffix codes
    tokens = [t for t in s.split() if t]
    if len(tokens) > 1:
        cleaned = " ".join(t for t in tokens if t not in {"fc", "cf", "afc", "sc", "ac", "as", "ss", "ssc"})
        if cleaned in TEAM_ALIASES:
            return TEAM_ALIASES[cleaned]

    return s


def core_team_tokens(name: str) -> str:
    """Return distinctive club tokens for fuzzy cross-source matching."""
    norm = normalize_team_name(name)
    tokens = [t for t in norm.split() if t not in _STRIP_TOKENS]
    return " ".join(tokens) if tokens else norm


def build_name_map(
    source_names: Iterable[str],
    target_names: Iterable[str],
    threshold: int = 84,
) -> dict[str, str]:
    """
    Map each name in `source_names` to its best match in `target_names`.
    Uses exact normalized match first, then core-token fuzzy match via rapidfuzz.
    """
    targets = [t for t in set(target_names) if isinstance(t, str) and t.strip()]
    if not targets:
        return {}

    norm_to_target: dict[str, str] = {}
    core_to_target: dict[str, str] = {}
    for t in targets:
        norm_to_target.setdefault(normalize_team_name(t), t)
        core_to_target.setdefault(core_team_tokens(t), t)

    core_choices = list(core_to_target.keys())
    mapping: dict[str, str] = {}

    for src in set(source_names):
        if not isinstance(src, str) or not src.strip():
            continue
        sn = normalize_team_name(src)
        if sn in norm_to_target:
            mapping[src] = norm_to_target[sn]
            continue

        sc = core_team_tokens(src)
        if sc in core_to_target:
            mapping[src] = core_to_target[sc]
            continue

        match = process.extractOne(sc, core_choices, scorer=fuzz.token_sort_ratio)
        if match is not None and match[1] >= threshold:
            mapping[src] = core_to_target[match[0]]
            continue

        # Secondary check with partial ratio for long club names (e.g. "Brighton & Hove Albion")
        match2 = process.extractOne(sc, core_choices, scorer=fuzz.WRatio)
        if match2 is not None and match2[1] >= max(threshold + 4, 88):
            mapping[src] = core_to_target[match2[0]]

    return mapping


def resolve_single_team(query: str, known_teams: Iterable[str], threshold: int = 72) -> str | None:
    """Resolve a user-provided team string (e.g. 'Man Utd') to a canonical known team."""
    teams = list(dict.fromkeys(t for t in known_teams if isinstance(t, str) and t.strip()))
    if not teams:
        return None
    q_norm = normalize_team_name(query)
    for t in teams:
        if t.lower() == query.lower().strip() or normalize_team_name(t) == q_norm:
            return t
    q_core = core_team_tokens(query)
    choices = {t: core_team_tokens(t) for t in teams}
    best = process.extractOne(q_core, choices, scorer=fuzz.WRatio)
    if best is not None and best[1] >= threshold:
        return best[2]
    return None
