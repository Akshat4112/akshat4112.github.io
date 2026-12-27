"""Verify retired About and Now pages redirect to appropriate localized routes."""

from pathlib import Path
from check_navigation_accessibility import Document


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "public"
    for language, prefix, anchor in (("en", "", "enterprise-ai-platform-engineering"),
                                      ("de", "/de", "enterprise-ki-plattformen")):
        local = root / language if prefix else root
        for route, destination in (
            ("about", f"{prefix}/"), ("now", f"{prefix}/work/#{anchor}")
        ):
            legacy = Document(local / route / "index.html")
            nodes = list(legacy.root.descendants())
            assert any(n.tag == "html" and n.attrs.get("lang") == language for n in nodes)
            assert any(n.attrs.get("http-equiv") == "refresh"
                       and n.attrs.get("content") == f"0; url={destination}" for n in nodes)
            assert any(n.tag == "a" and n.attrs.get("href") == destination for n in nodes)
            assert any(n.attrs.get("name") == "robots" and n.attrs.get("content") == "noindex" for n in nodes)
            assert not any(n.tag == "h2" for n in nodes)
        work = Document(local / "work/index.html")
        assert any(n.tag == "h2" and n.attrs.get("id") == anchor for n in work.root.descendants())
    print("Both localized About and Now redirects verified; no duplicate biography.")


if __name__ == "__main__":
    main()
