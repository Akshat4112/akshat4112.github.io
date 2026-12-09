"""Check that old Now URLs take readers to the bilingual About sections."""

from pathlib import Path

from check_navigation_accessibility import Document


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "public"
    for language, prefix, heading in (("en", "", "Currently"), ("de", "/de", "Aktuell")):
        local = root / language if prefix else root
        destination = f"{prefix}/about/#currently"
        legacy = Document(local / "now/index.html")
        assert any(node.tag == "html" and node.attrs.get("lang") == language
                   for node in legacy.root.descendants())
        assert any(node.attrs.get("http-equiv") == "refresh"
                   and node.attrs.get("content") == f"0; url={destination}"
                   for node in legacy.root.descendants())
        assert any(node.tag == "a" and node.attrs.get("href") == destination
                   for node in legacy.root.descendants())

        about = Document(local / "about/index.html")
        assert any(node.tag == "h2" and node.attrs.get("id") == "currently"
                   and node.text().rstrip("#") == heading
                   for node in about.root.descendants())
    print("Both legacy Now routes lead to their localized Currently section.")


if __name__ == "__main__":
    main()
