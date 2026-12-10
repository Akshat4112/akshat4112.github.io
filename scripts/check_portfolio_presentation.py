"""Check the rendered bilingual portfolio navigation and selected content."""

from pathlib import Path
from urllib.parse import urlparse

from check_navigation_accessibility import Document


MAIN_ROUTES = ("", "work/", "publications/", "posts/", "about/")
FEATURED_ARTICLES = (
    "/posts/llm-agents/",
    "/posts/evaluating-llms/",
    "/posts/model-extraction-attacks/",
    "/posts/speaker-anonymization/",
)


def links(node):
    return [child for child in node.descendants() if child.tag == "a"]


def hrefs(node):
    return [link.attrs["href"] for link in links(node)]


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "public"
    for prefix, language, experience in (("", "en", "experience"), ("/de", "de", "berufserfahrung")):
        local = root / prefix.strip("/")
        for route in (*MAIN_ROUTES, "cv/"):
            page = Document(local / route / "index.html")
            menu = next(node for node in page.root.descendants() if node.attrs.get("id") == "menu")
            assert [urlparse(url).path for url in hrefs(menu)] == [
                f"{prefix}/{entry}" for entry in MAIN_ROUTES[1:]
            ], (language, route)
            assert urlparse(hrefs(page.elements("logo")[0])[0]).path == f"{prefix}/"
            assert hrefs(page.elements("language-selector")[0]) == [f"/{route}", f"/de/{route}"]

            footer = page.elements("footer")[0]
            actions = page.elements("footer-actions")[0]
            assert actions.tag == "nav" and actions.attrs.get("aria-label")
            assert "Akshat Gupta" in footer.text()
            assert hrefs(actions) == [
                "mailto:akshat41121995@gmail.com", "https://github.com/Akshat4112",
                "https://www.linkedin.com/in/akshat-rg/", f"{prefix}/privacy/",
            ]
            assert page.elements("analytics-footer-link")[0].text() == (
                "Datenschutz" if prefix else "Privacy"
            )

        home = Document(local / "index.html")
        portrait = home.elements("intro-portrait")[0]
        assert portrait.attrs.get("src") == "/akshat_gupta.jpg"
        assert all(portrait.attrs.get(name) for name in ("alt", "width", "height"))
        assert "https://additiv.com/" in hrefs(home.elements("intro-opening")[0])
        assert hrefs(home.elements("intro-actions")[0]) == [f"{prefix}/work/", f"{prefix}/cv/"]

        bio = home.elements("intro-bio")[0]
        assert len([node for node in bio.descendants() if node.tag == "p"]) == 7
        assert {f"{prefix}/posts/", "https://github.com/Akshat4112/speaker-diffusion",
                "https://github.com/Akshat4112/Glyphnet",
                "https://github.com/Akshat4112/unsupervised-speaker-diarization"} <= set(hrefs(bio))

        selected = home.elements("intro-selected")[0]
        assert hrefs(selected) == [
            f"{prefix}/work/#pdf-tools", f"{prefix}/publications/#glyphnet", FEATURED_ARTICLES[1]
        ]
        for url in hrefs(selected):
            target = urlparse(url)
            destination = Document(root / target.path.strip("/") / "index.html")
            if target.fragment:
                assert any(node.attrs.get("id") == target.fragment
                           for node in destination.root.descendants()), url

        about = Document(local / "about/index.html")
        cv = Document(local / "cv/index.html")
        for page in (home, about):
            cv_link = page.elements("cv-link")[0]
            assert cv_link.attrs.get("href") == f"{prefix}/cv/"
            assert "data-cv-link" in cv_link.attrs
        for page in (about, cv):
            assert any(node.attrs.get("id") == experience for node in page.root.descendants())
        assert "additiv" in cv.elements("post-content")[0].text()

        work = Document(local / "work/index.html").elements("post-content")[0]
        assert [node.attrs.get("id") for node in work.descendants() if node.tag == "h2"][:3] == [
            "pdf-tools", "immopilot-de", "nettopilot-de",
        ]
        assert any(node.tag == "img" and node.attrs.get("src") == "/projects/pdf-tools-home.jpg"
                   for node in work.descendants())

        research = Document(local / "publications/index.html").elements("post-content")[0]
        assert [node.attrs.get("id") for node in research.descendants() if node.tag == "h2"] == [
            "glyphnet", "kggldm", "speakerdiff",
        ]
        assert {"/publications/glyphnet/", "https://arxiv.org/abs/2306.10392",
                "https://huggingface.co/datasets/Akshat4112/Glyphnet",
                "https://www.ki.uni-stuttgart.de/departments/ac/teaching/student-theses/KGGLDM--Knowledge-Graph-Guided-Diffusion-Models-for-advanced-learning/",
                "https://github.com/Akshat4112/speaker-diffusion"} <= set(hrefs(research))

        writing = Document(local / "posts/index.html")
        featured = writing.elements("featured-writing")[0]
        assert hrefs(featured) == list(FEATURED_ARTICLES)
        if prefix:
            assert len([node for node in featured.descendants() if node.has_class("language-badge")]) == 4
            assert all(link.attrs.get("hreflang") == "en" for link in links(featured))
        assert not Document(root / "posts/page/2/index.html").elements("featured-writing")

    for path in root.rglob("*.html"):
        assert not any("1Qj6kaZXM40ixUgOAewhZlTj57piWERSw" in url
                       for url in hrefs(Document(path).root)), f"Retired CV link: {path}"
    print("Bilingual navigation, footer, web CV, and featured portfolio content verified.")


if __name__ == "__main__":
    main()
