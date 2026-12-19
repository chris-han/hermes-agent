"""Bounded official Tender catalog discovery for the existing Cloud Work owner."""
from dataclasses import dataclass
from html.parser import HTMLParser
import re
from urllib.parse import parse_qs, quote, urlencode, urljoin, urlsplit


@dataclass(frozen=True)
class Catalog:
    publisher: str
    listing_url: str
    instrument_key: str
    title: str


CATALOGS = {
    "moj-tender-regulation": Catalog(
        publisher="Ministry of Justice",
        listing_url="https://xzfg.moj.gov.cn/SearchTitleFront?" + urlencode({
            "SiteID": 122, "Query": "招标投标", "Type": 1, "QueryAll": "招标投标ZVING1",
        }),
        instrument_key="cn.state-council.tender-implementation-regulation",
        title="中华人民共和国招标投标法实施条例",
    ),
    "gazette-central-enterprise-procurement": Catalog(
        publisher="State Council Gazette",
        listing_url="https://www.gov.cn/gongbao/2024/issue_11566/",
        instrument_key="cn.sasac-ndrc.central-enterprise-procurement-guidance",
        title="关于规范中央企业采购管理工作的指导意见",
    ),
}


@dataclass(frozen=True)
class CatalogEntry:
    instrument_key: str
    publisher_version_key: str
    title: str
    original_url: str


@dataclass(frozen=True)
class CatalogDiscovery:
    entries: tuple[CatalogEntry, ...]
    complete: bool
    unresolved: str | None = None


class _Listing(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.total = None
        self.links = []
        self._divs = []
        self._anchor = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "input" and attrs.get("id") == "law-total":
            self.total = attrs.get("value")
        elif tag == "div":
            self._divs.append("title" in (attrs.get("class") or "").split())
        elif tag == "a" and attrs.get("href"):
            self._anchor = (attrs["href"], any(self._divs), [])

    def handle_data(self, data):
        if self._anchor is not None:
            self._anchor[2].append(data)

    def handle_endtag(self, tag):
        if tag == "div" and self._divs:
            self._divs.pop()
        elif tag == "a" and self._anchor is not None:
            href, title_field, text = self._anchor
            self.links.append((href, title_field, "".join("".join(text).split())))
            self._anchor = None


def discover_catalog(catalog: Catalog, text: str) -> CatalogDiscovery:
    parsed = _Listing()
    parsed.feed(text)
    parsed.close()
    scope = urlsplit(catalog.listing_url)
    entries = set()
    unexpected_link = False
    ministry = scope.hostname == "xzfg.moj.gov.cn"
    for href, title_field, title in parsed.links:
        relevant = title_field and title == catalog.title if ministry else catalog.title in title
        if not relevant:
            continue
        url = quote(urljoin(catalog.listing_url, href), safe=":/?&=%+;,@-._~")
        detail = urlsplit(url)
        if (detail.scheme != "https" or detail.netloc != scope.netloc or detail.fragment):
            unexpected_link = True
            continue
        if ministry:
            versions = parse_qs(detail.query).get("LawID", [])
            valid = (detail.path == "/front/law/detail" and len(versions) == 1
                     and bool(re.fullmatch(r"[0-9]+", versions[0])))
            version = versions[0] if valid else ""
        else:
            match = re.fullmatch(re.escape(scope.path) + r"[0-9]{6}/content_([0-9]+)\.html", detail.path)
            valid = match is not None and not detail.query
            version = match[1] if valid else ""
        if not valid:
            unexpected_link = True
            continue
        entries.add(CatalogEntry(catalog.instrument_key, version, catalog.title, url))
    result = tuple(sorted(entries, key=lambda item: item.original_url))
    if unexpected_link or len(result) != 1:
        return CatalogDiscovery(result, False, "EXPECTED_CATALOG_INSTRUMENT_UNRESOLVED")
    if ministry and parsed.total != "1":
        return CatalogDiscovery(result, False, "PUBLISHER_RESULT_COUNT_OUTSIDE_BOUNDED_SLICE")
    return CatalogDiscovery(result, True)


HISTORICAL_CATALOG = Catalog(
    publisher="Retained NDRC and State Council originals",
    listing_url="",
    instrument_key="cn.tender.article3.construction-threshold-dependency",
    title="Order No. 3 to Order No. 16 construction threshold transition",
)

# M0–M5 retained exact originals, replayed only in a signed DEVELOPMENT scope.
HISTORICAL_ORIGINALS = {
    "baseline": (
        CatalogEntry("cn.ndrc.order-3-2000", "ndrc-order-3-2000",
                     "工程建设项目招标范围和规模标准规定",
                     "https://www.ndrc.gov.cn/xwdt/xwfb/200507/t20050708_958707.html"),
        "sha256:ec10b79b1b276fa3a27726112727a99db00b60207e5690a2d5b47f6797face4e",
    ),
    "successor": (
        CatalogEntry("cn.ndrc.order-16-2018", "ndrc-order-16-2018",
                     "必须招标的工程项目规定",
                     "https://zfxxgk.ndrc.gov.cn/web/iteminfo.jsp?id=18461"),
        "sha256:7325ea2780393a3146fb49195efe9d325b38b32f18418d9a394ecb1fe3003a70",
    ),
    "repeal": (
        CatalogEntry("cn.state-council.tender-order-reply-2018", "state-council-reply-2018",
                     "国务院关于《必须招标的工程项目规定》的批复",
                     "https://app.www.gov.cn/govdata/gov/201803/21/421804/article.html"),
        "sha256:eea126e7280e7d305a1bb4fb76535c0e0d2547e69a5c6053d78655bfb50082d2",
    ),
}
